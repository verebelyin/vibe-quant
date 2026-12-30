"""Runs the operator commands queued for a paper session, and reports a failing queue.

The commands (halt, kill, pause, resume, close_all) are claimed from the state DB on their own
worker thread and executed on the event loop, in queue order. A claimed row whose outcome could
not be written stays ``running`` until the next start fails it (``fail_stale_running``).
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Protocol

from vibe_quant.logging.events import EventType
from vibe_quant.paper.command_channel import (
    COMMAND_CLAIM_FAILURE_LIMIT,
    COMMAND_CLAIM_STALL_S,
    STALL_LABEL,
    failed_alert_text,
    guard_state_text,
    restored_alert_text,
)
from vibe_quant.paper.guard import (
    CLOSE_ALL_NOT_CHECKED,
    HOLD_NOT_SENT_PREFIX,
    GuardState,
    HaltReason,
)
from vibe_quant.paper.journal import Alert
from vibe_quant.paper.persistence import StoreWorker, wait_future

if TYPE_CHECKING:
    from collections.abc import Callable
    from concurrent.futures import Future

    from vibe_quant.paper.config import PaperTradingConfig
    from vibe_quant.paper.entry_pause import EntryPause
    from vibe_quant.paper.guard import CloseAllResult, TradingGuard
    from vibe_quant.paper.journal import SessionJournal
    from vibe_quant.paper.node_status import NodeStatus
    from vibe_quant.paper.persistence import PaperCommand, PaperCommandQueue

#: Moved out of the node: keep its logger name, so an operator's log filter stays valid.
logger = logging.getLogger("vibe_quant.paper.node")


class OperatorActions(Protocol):
    """What an operator command may do to the session; the node implements it."""

    def halt(self, reason: HaltReason, message: str | None = None) -> None: ...

    def pause(self) -> None: ...

    def resume(self) -> tuple[bool, str]: ...

    def close_all_positions(self) -> CloseAllResult: ...


class CommandRunner:
    """Claims queued operator commands, runs them in order and writes each outcome."""

    _NOT_EXECUTED = "node stopping; command not executed"
    #: J2: what a row left ``running`` by a previous process gets - its outcome is unknown.
    STALE_RUNNING = "node restarted; command outcome unknown (was running when the node stopped)"
    #: J5: a close_all cancelled after its flatten orders went out, flat still unconfirmed.
    _FLAT_NOT_CONFIRMED = "node stopping; close_all issued, flat not confirmed"

    def __init__(
        self,
        config: PaperTradingConfig,
        status: NodeStatus,
        journal: SessionJournal,
        entries: EntryPause,
        actions: OperatorActions,
        *,
        guard: Callable[[], TradingGuard | None],
        trading_node: Callable[[], Any],
    ) -> None:
        self._config = config
        self._status = status
        self._journal = journal
        self._entries = entries
        self._actions = actions
        self._guard = guard
        self._trading_node = trading_node
        #: The open queue; None before start-up opened it and after the shutdown closed it.
        self.queue: PaperCommandQueue | None = None
        # T2b/B2: the command queue has its own worker, which closes its store after its
        # last job (R19d), so the loop never blocks on the DB.
        self.worker = StoreWorker("vq-paper-cmd")
        #: J5: True once the executing close_all has issued its flatten orders; read by
        #: ``process`` when that command is cancelled while the flatten confirms.
        self.flatten_issued: bool = False
        #: 3fg9d: a control-loop claim that gave no answer in time; polled again next tick
        #: (never a second claim queued behind it).
        self.claim_inflight: Future[list[PaperCommand]] | None = None
        #: 3fg9d: claimed rows after one whose outcome write raised; run first on the next
        #: tick, so no later recovery lifts the entry block past a queued halt/kill.
        self.unrun: list[PaperCommand] = []
        #: R2 (68m53): a claimed batch is running; the channel's pause is not lifted
        #: until it finished (its streak was already reset by the good claim).
        self.batch_running = False

    @property
    def waiting(self) -> bool:
        """A claimed command is running, or waits behind one that failed (R2, 3fg9d)."""
        return self.batch_running or bool(self.unrun)

    async def process(self, *, startup_halts_only: bool = False) -> None:
        """Execute queued operator commands for this trader.

        ``startup_halts_only`` is the pre-NT drain: only the leading halts/kills that
        no pending resume precedes are claimed (see ``claim_startup_halts``).
        """
        commands = self.queue
        if commands is None:
            return
        if self.unrun:
            # 3fg9d: rows claimed earlier whose predecessor's outcome write raised.
            leftover, self.unrun = self.unrun, []
            self.batch_running = True
            try:
                await self._run(commands, leftover)
            finally:
                self.batch_running = False
        claim_fn = commands.claim_startup_halts if startup_halts_only else commands.claim_pending
        claim = self.claim_inflight
        if claim is None:
            claim = self.worker.submit(claim_fn, self._config.trader_id)
        try:
            # 3fg9d: a claim that gives no answer (busy DB lock, NFS) counts as a failed
            # claim after COMMAND_CLAIM_STALL_S; its future is kept and polled again
            # next tick, so its rows are executed (never left running) once it returns.
            # wi1m0(b): the start-up drain is bounded the same way - a hung drain blocks
            # entries at its first failure (limit 1) and alerts, instead of holding the
            # start with no word to the operator.
            self.claim_inflight = claim
            if not await wait_future(claim, COMMAND_CLAIM_STALL_S):
                self._claim_failed(STALL_LABEL, startup=startup_halts_only)
                return
            self.claim_inflight = None
            claimed: list[PaperCommand] = claim.result()
        except asyncio.CancelledError:
            # The worker may still finish the claim: fail those rows (never leave 'running').
            self.claim_inflight = None
            self.worker.submit(self._fail_claimed, commands, claim, [])
            raise
        except Exception as exc:
            # 3fg9d: a queued halt/kill is unreadable while claims fail. Count it (class
            # only), block entries once the streak is long enough, then let the caller log.
            self.claim_inflight = None
            self._claim_failed(type(exc).__name__, startup=startup_halts_only)
            raise
        # R2 (68m53): from the streak reset until the batch ran, nothing may lift the
        # channel's pause (a venue pass would reopen entries ahead of a claimed kill).
        self.batch_running = True
        try:
            self._entries.channel.record_success()
            await self._run(commands, claimed)
        finally:
            self.batch_running = False
        self._finish_recovery()

    async def _run(self, commands: PaperCommandQueue, claimed: list[PaperCommand]) -> None:
        """Execute claimed commands in order and write each outcome.

        An outcome write that raises leaves the rows after it ``running`` with nobody to
        run them: they are kept in ``unrun`` and run first on the next tick
        (3fg9d), so a later recovery never lifts the entry block past a queued halt/kill.
        """
        for index, cmd in enumerate(claimed):
            finishing = False  # True once the command ran and its outcome is being written
            # J5: set by a close_all once its flatten orders are out; read by the
            # CancelledError handler below so such a row does not claim it never ran.
            self.flatten_issued = False
            try:
                try:
                    ok, result, error = await self.execute(cmd)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    # ott8r: class only (R1b) - the command name identifies the command,
                    # while ``logger.exception`` would print its text and the active
                    # exception's ``__context__`` chain (a fetch error with signature/apiKey).
                    logger.error("paper command %s failed (%s)", cmd.command, type(exc).__name__)
                    finishing = True
                    await self.worker.run(
                        commands.fail,
                        cmd.id,
                        f"{type(exc).__name__}: command failed; see the paper node log",
                    )
                    continue
                finishing = True
                if ok:
                    await self.worker.run(commands.complete, cmd.id, result)
                else:
                    await self.worker.run(commands.fail, cmd.id, error or "failed", result)
            except Exception:
                self.unrun = claimed[index + 1 :]
                raise
            except asyncio.CancelledError:
                # A command whose outcome write was in flight keeps that write.
                rest = claimed[index + 1 :] if finishing else claimed[index:]
                # J5: the head of ``rest`` is the command that was executing, and only a
                # command still executing (``not finishing``) can have just issued a flatten.
                self.worker.submit(
                    self._fail_claimed,
                    commands,
                    None,
                    rest,
                    self.flatten_issued and not finishing,
                )
                raise

    def _claim_failed(self, error: str, *, startup: bool) -> None:
        """Count one failed claim; at the limit block entries and alert once per streak.

        The start-up drain blocks on its first failure (a kill queued for this start is
        unreadable and NT is about to trade). Never raises: the claim error must reach
        the caller unchanged.
        """
        channel = self._entries.channel
        limit = 1 if startup else COMMAND_CLAIM_FAILURE_LIMIT
        first = channel.record_failure(error, limit=limit)
        if not channel.blocking:
            return
        blocked_now = self._entries.block()
        if first and channel.owns_pause:
            # R9: a block that starts on the node's own pause (e.g. venue PENDING) takes
            # over its text; an operator pause keeps the operator's text.
            self._entries.retell()
        if not first:
            return
        guard = self._guard()
        entries, entries_text = self._entries.after_block(blocked_now)
        state_text = (
            guard_state_text(guard.guard_state, guard.halt_reason) if guard is not None else "none"
        )
        try:
            self._journal.record(
                EventType.RISK_CHECK,
                {
                    "action": "command_channel_failed",
                    "failures": channel.failures,
                    "error_type": error,
                    "entries": entries,
                    "state": state_text,
                    "passed": False,
                },
                alert=Alert(
                    "error",
                    failed_alert_text(
                        self._config.trader_id, channel.failures, error, entries_text
                    ),
                    critical=True,
                ),
            )
        except Exception as exc:
            logger.error("command channel alert failed (%s)", type(exc).__name__)

    def _finish_recovery(self) -> None:
        """After a claim succeeded AND its batch ran: lift the channel's own pause, report.

        Only the pause this channel set (``owns_pause``) is ever lifted, and only from
        PAUSED: a halt stays (the operator resumes it), an operator pause stays (the
        ``pause`` command cleared the ownership). ``resume`` refuses without a fresh
        kill-switch read; the pause then stays owned and the next good claim retries.
        """
        channel = self._entries.channel
        guard = self._guard()
        # R9: the text the channel's block left on the guard (``block_message``), retold
        # if a pause outlives it; any other pause text (an operator's) is never released.
        released = None
        if (
            guard is not None
            and channel.unreported_recovery is not None
            and guard.message.startswith("command channel failing (")
        ):
            released = guard.message
        self._entries.lift()
        if channel.owns_pause:
            # A refused lift (stale kill-switch read): the next good claim retries it, so
            # the text never says an operator must resume.
            released = None
        self._entries.retell(released=released)
        failures = channel.unreported_recovery
        if failures is None:
            return
        # Cleared before the write: a raising write must not repeat the alert every tick.
        channel.unreported_recovery = None
        blocked = guard is not None and guard.guard_state != GuardState.RUNNING
        state_text = (
            guard_state_text(guard.guard_state, guard.halt_reason) if guard is not None else "none"
        )
        entries = f"entries stay blocked ({state_text})" if blocked else "entries resumed"
        try:
            self._journal.record(
                EventType.RISK_CHECK,
                {
                    "action": "command_channel_restored",
                    "failures": failures,
                    "entries": "blocked" if blocked else "resumed",
                    "state": state_text,
                    "passed": True,
                },
                # Critical: the 60 s per-type limit would drop it right after the streak's own
                # critical failure alert, leaving the operator on "entries blocked".
                alert=Alert(
                    "error",
                    restored_alert_text(self._config.trader_id, failures, entries),
                    critical=True,
                ),
            )
        except Exception as exc:
            logger.error("command channel alert failed (%s)", type(exc).__name__)

    @classmethod
    def _fail_claimed(
        cls,
        commands: PaperCommandQueue,
        claim: Future[list[PaperCommand]] | None,
        rest: list[PaperCommand],
        flatten_issued: bool = False,
    ) -> None:
        """Worker job: fail claimed-but-unexecuted commands (runs after the claim returned).

        ``flatten_issued``: the first unexecuted command (``rest[0]``) is a close_all whose
        flatten orders are already out, so its row says so instead of "not executed".
        """
        pending = list(rest)
        if claim is not None and not claim.cancelled() and claim.exception() is None:
            pending.extend(claim.result())
        for index, cmd in enumerate(pending):
            error = cls._FLAT_NOT_CONFIRMED if index == 0 and flatten_issued else cls._NOT_EXECUTED
            commands.fail(cmd.id, error)

    def fail_leftovers(self) -> None:
        """The control loop ended: fail what it claimed and can no longer run."""
        # 3fg9d: a stalled claim kept between ticks has no poller left; whatever it claims
        # ends failed (never left running) once the worker returns from it.
        inflight = self.claim_inflight
        self.claim_inflight = None
        if inflight is not None and self.queue is not None:
            self.worker.submit(self._fail_claimed, self.queue, inflight, [])
        unrun, self.unrun = self.unrun, []
        if unrun and self.queue is not None:
            self.worker.submit(self._fail_claimed, self.queue, None, unrun)

    async def execute(self, cmd: PaperCommand) -> tuple[bool, dict[str, Any], str | None]:
        payload = cmd.payload or {}
        message = str(payload.get("message") or f"{cmd.command} via API")
        if cmd.command == "halt":
            self._actions.halt(HaltReason.MANUAL, message)
            return True, self._state_payload(), None
        if cmd.command == "kill":
            self._actions.halt(HaltReason.KILL_SWITCH, message)
            return True, self._state_payload(), None
        if cmd.command == "pause":
            # An operator pause is never the channel's to lift on recovery.
            self._entries.channel.owns_pause = False
            self._actions.pause()
            return True, self._state_payload(), None
        if cmd.command == "resume":
            ok, msg = self._actions.resume()
            return ok, {**self._state_payload(), "message": msg}, None if ok else msg
        if cmd.command == "close_all":
            wait = float(payload.get("wait_secs", 10.0))
            result = self._actions.close_all_positions()
            if any(
                e.startswith(HOLD_NOT_SENT_PREFIX) or e == CLOSE_ALL_NOT_CHECKED
                for e in result.errors
            ):
                # Nothing went out (venue hold, or Binance not checked yet): fail now,
                # never wait for a flat book.
                return False, result.to_dict(), "; ".join(result.errors)
            # J5: from here on the flatten orders are out; a cancellation landing in
            # ``wait_flat`` must not report this command as never executed.
            self.flatten_issued = True
            still_open = await self.wait_flat(wait)
            out: dict[str, Any] = {**result.to_dict(), "still_open": still_open}
            errors = list(result.errors)
            if still_open:
                errors.append(f"positions still open after {wait:.0f}s: {still_open}")
            if errors:
                return False, out, "; ".join(errors)
            return True, out, None
        return False, {}, f"unknown command {cmd.command!r}"

    def _state_payload(self) -> dict[str, Any]:
        return {
            "state": self._status.state.value,
            "halt_reason": self._status.halt_reason.value if self._status.halt_reason else None,
            "message": self._status.shown_message(),
        }

    def _open_position_ids(self) -> list[str]:
        cache = getattr(self._trading_node(), "cache", None)
        if cache is None:
            return []
        return [str(p.id) for p in cache.positions_open()]

    async def wait_flat(self, timeout: float) -> list[str]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            still = self._open_position_ids()
            if not still or loop.time() >= deadline:
                return still
            await asyncio.sleep(0.25)


__all__ = ["CommandRunner", "OperatorActions"]
