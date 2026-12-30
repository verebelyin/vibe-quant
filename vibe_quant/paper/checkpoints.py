"""The paper session's checkpoints: what is captured, saved, and restored at the next start.

Everything is captured on the event loop and written by one worker thread, in capture order,
so the loop never waits for the database. The node owns when to save; this module owns what a
checkpoint holds and what a restored one puts back.
"""

from __future__ import annotations

import asyncio
import logging
import os
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from vibe_quant.logging.events import EventType
from vibe_quant.paper import lineage
from vibe_quant.paper.config import account_id as binance_account_id
from vibe_quant.paper.guard import HaltReason
from vibe_quant.paper.node_status import NodeState
from vibe_quant.paper.persistence import StateCheckpoint, StoreWorker, wait_future

if TYPE_CHECKING:
    from collections.abc import Callable
    from concurrent.futures import Future

    from vibe_quant.paper.config import PaperTradingConfig
    from vibe_quant.paper.guard import RestoredHalt, RiskState, TradingGuard
    from vibe_quant.paper.journal import SessionJournal
    from vibe_quant.paper.liquidation_task import LiquidationTask
    from vibe_quant.paper.node_status import NodeStatus
    from vibe_quant.paper.persistence import StatePersistence
    from vibe_quant.paper.run_config import ResolvedRunConfig

#: Moved out of the node: keep its logger name, so an operator's log filter stays valid.
logger = logging.getLogger("vibe_quant.paper.node")

# R19c: the final shutdown checkpoint is waited at most this long; R19d: a store worker's
# close is waited at most this long (a hung statement closes after it returns).
SHUTDOWN_CHECKPOINT_WAIT_S = 10.0


class Checkpoints:
    """Captures, saves and restores the session's state.

    Args:
        trading_node: The NT node; its cache and portfolio are read, never changed.
        latched_hold: The status keys of a terminal venue hold, empty without one.
        ownership: The status keys of the bot's own-order record.
        adopt_ownership: Takes the restored own-order record; called before anything in
            ``restore`` that can raise, so a failed start never saves an empty record.
        on_startup_saved: A save landed after the start-up checkpoint had failed.
    """

    def __init__(
        self,
        config: PaperTradingConfig,
        status: NodeStatus,
        journal: SessionJournal,
        liquidation: LiquidationTask,
        *,
        trading_node: Callable[[], Any],
        guard: Callable[[], TradingGuard | None],
        resolved: Callable[[], ResolvedRunConfig | None],
        latched_hold: Callable[[], dict[str, object]],
        ownership: Callable[[], dict[str, object]],
        adopt_ownership: Callable[[object], None],
        on_startup_saved: Callable[[], None],
    ) -> None:
        self._config = config
        self._status = status
        self._journal = journal
        self._liquidation = liquidation
        self._trading_node = trading_node
        self._guard = guard
        self._resolved = resolved
        self._latched_hold = latched_hold
        self._ownership = ownership
        self._adopt_ownership = adopt_ownership
        self._on_startup_saved = on_startup_saved
        #: The open store; None before start-up opened it and once the shutdown took it.
        self.persistence: StatePersistence | None = None
        # T2b/B2: ALL checkpoint writes go through one FIFO worker (capture order =
        # write order); it closes the store after its last job (R19d).
        self.worker = StoreWorker("vq-paper-db")
        self.restored_risk: RiskState | None = None
        #: trader_id whose checkpoint supplied ``restored_risk`` when it is not our own.
        self.risk_inherited_from: str | None = None
        self.restored_halt: RestoredHalt | None = None
        #: The hung start-up checkpoint failed late: a later successful save lifts its block.
        self.startup_failed = False
        self._loop: asyncio.AbstractEventLoop | None = None
        # R26: entries already logged, so a repeated snapshot failure logs once.
        self._snapshot_failures_logged: set[str] = set()

    def capture(self) -> StateCheckpoint:
        """Capture current node state for persistence.

        Reads open positions/orders and per-account balances off the
        TradingNode cache so a crash-restart can reconcile against the
        live venue. Before ``node.build()`` and after teardown the cache
        is unavailable — in those cases we emit an empty snapshot rather
        than propagate an exception that would kill the periodic
        checkpoint loop.

        R21-R26: one unreadable item (or a listing that itself raises) must
        not hide the others. Each failure lands in
        ``node_status["snapshot_errors"]`` as ``"<kind> <id>: <ExceptionClass>"``
        and is logged once per process; a clean capture adds no key.
        """
        positions: dict[str, object] = {}
        orders: dict[str, object] = {}
        balance: dict[str, object] = {}
        snapshot_errors: list[str] = []
        resolved = self._resolved()

        cache = getattr(self._trading_node(), "cache", None)
        portfolio = getattr(self._trading_node(), "portfolio", None)
        if cache is not None:
            try:
                open_positions = list(cache.positions_open())
            except Exception as exc:
                self._log_snapshot_failure("positions", exc, snapshot_errors)
            else:
                for index, pos in enumerate(open_positions, start=1):
                    try:
                        position_id = str(pos.id.value)
                    except Exception as exc:
                        self._log_snapshot_failure(f"position #{index}", exc, snapshot_errors)
                        continue
                    try:
                        data = pos.to_dict()
                    except Exception as exc:
                        self._log_snapshot_failure(f"position {position_id}", exc, snapshot_errors)
                        continue
                    try:
                        data["unrealized_pnl"] = self._unrealized_pnl(portfolio, pos)
                    except Exception as exc:
                        data["unrealized_pnl"] = None
                        self._log_snapshot_failure(
                            f"unrealized_pnl {position_id}", exc, snapshot_errors
                        )
                    data["leverage"] = resolved.leverage if resolved else None
                    positions[position_id] = data
                # R21/R22: the live count, so one unserializable position keeps the
                # others and the API still reports how many the venue holds. Only a
                # raising listing leaves the previous value untouched.
                self._status.positions = len(open_positions)

            try:
                open_orders = list(cache.orders_open())
            except Exception as exc:
                self._log_snapshot_failure("orders", exc, snapshot_errors)
            else:
                for index, order in enumerate(open_orders, start=1):
                    try:
                        order_id = str(order.client_order_id.value)
                    except Exception as exc:
                        self._log_snapshot_failure(f"order #{index}", exc, snapshot_errors)
                        continue
                    try:
                        orders[order_id] = order.to_dict()
                    except Exception as exc:
                        self._log_snapshot_failure(f"order {order_id}", exc, snapshot_errors)

            try:
                open_accounts = list(cache.accounts())
            except Exception as exc:
                self._log_snapshot_failure("accounts", exc, snapshot_errors)
            else:
                for index, account in enumerate(open_accounts, start=1):
                    try:
                        account_id = str(account.id.value)
                    except Exception as exc:
                        self._log_snapshot_failure(f"account #{index}", exc, snapshot_errors)
                        continue
                    try:
                        balance[account_id] = self._serialize_account_balance(account)
                    except Exception as exc:
                        self._log_snapshot_failure(f"account {account_id}", exc, snapshot_errors)

        node_status: dict[str, object] = dict(self._status.to_dict())
        node_status["trader_id"] = self._config.trader_id
        # P1-R5: the status API shows this checkpoint only for the job running this pid.
        node_status["pid"] = os.getpid()
        node_status.update(self._latched_hold())
        node_status["testnet"] = self._config.binance.testnet
        node_status.update(self._ownership())
        # 3fqw9: the account identity (secret-free fingerprint) lets the next session
        # on this account find the newest checkpoint whatever its trader_id.
        node_status["account"] = binance_account_id(self._config.binance)
        guard = self._guard()
        if guard is not None:
            guard_status = guard.status()
            node_status["risk"] = guard_status["risk"]
            node_status["guard"] = guard_status
        elif self.restored_risk is not None:
            # H19: no guard yet (failed restart) - persist the restored risk
            # bookkeeping instead of wiping it from the checkpoint.
            node_status["risk"] = self.restored_risk.to_dict()
        if resolved is not None:
            node_status["config_diff"] = resolved.diff
            node_status["validation_run_id"] = self._config.validation_run_id
            node_status["leverage"] = resolved.leverage
        watch = self._liquidation.state()
        if watch is not None:
            node_status["liquidation_watch"] = watch
        if snapshot_errors:
            node_status["snapshot_errors"] = snapshot_errors

        return StateCheckpoint(
            trader_id=self._config.trader_id,
            positions=positions,
            orders=orders,
            balance=balance,
            node_status=node_status,
        )

    def _log_snapshot_failure(self, item: str, exc: BaseException, errors: list[str]) -> None:
        """Record one unserializable checkpoint item; log it once per process.

        Class only: a capture can run under an active exception (a failing
        guard-transition write leaves its error chained), so the exception
        text - and its ``__context__`` - must never reach the log.
        """
        entry = f"{item}: {type(exc).__name__}"
        errors.append(entry)
        if entry in self._snapshot_failures_logged:
            return
        self._snapshot_failures_logged.add(entry)
        logger.error("checkpoint snapshot item failed: %s", entry)

    @staticmethod
    def _unrealized_pnl(portfolio: Any, pos: Any) -> float | None:
        if portfolio is None:
            return None
        pnl = portfolio.unrealized_pnl(pos.instrument_id)
        return float(pnl) if pnl is not None else None

    @staticmethod
    def _serialize_account_balance(account: object) -> dict[str, dict[str, str]]:
        """Serialize AccountBalance data to a JSON-friendly shape.

        Returns ``{"total": {CCY: amount_str}, "free": {...}, "locked": {...}}``.
        """

        def _as_currency_amounts(balances: object) -> dict[str, str]:
            out: dict[str, str] = {}
            if balances is None:
                return out
            items = balances.items() if hasattr(balances, "items") else []
            for currency, money in items:
                code = getattr(currency, "code", str(currency))
                amount = money.as_decimal() if hasattr(money, "as_decimal") else money
                out[code] = str(amount)
            return out

        return {
            "total": _as_currency_amounts(getattr(account, "balances_total", lambda: None)()),
            "free": _as_currency_amounts(getattr(account, "balances_free", lambda: None)()),
            "locked": _as_currency_amounts(getattr(account, "balances_locked", lambda: None)()),
        }

    def save_now(self) -> None:
        if self.persistence is None:
            return
        try:
            # Capture on the loop, write on the FIFO worker: no DB call on the loop.
            after_failure = self.startup_failed
            future = self.worker.submit(self.persistence.save_checkpoint, self.capture())
            future.add_done_callback(self._log_save_failure)
            if after_failure:  # only a save submitted after the failure counts
                future.add_done_callback(self._saved_after_failure)
        except Exception as exc:
            # s3pqx: class only - this now always runs in a finally after a failed
            # guard-transition write (bykze), so an active exception is present and
            # ``logger.exception`` would print that error and its ``__context__`` chain
            # next to this one. Same rule as _check_connectivity / journal.record(alert=...).
            logger.error("immediate checkpoint failed (%s)", type(exc).__name__)

    @staticmethod
    def _log_save_failure(future: Future[Any]) -> None:
        """Done-callback of a worker save: class only (see ``save_now``)."""
        if not future.cancelled() and (exc := future.exception()) is not None:
            logger.error("immediate checkpoint failed (%s)", type(exc).__name__)

    async def final(self, persistence: StatePersistence) -> None:
        """R19c: submit the final save and wait at most ``SHUTDOWN_CHECKPOINT_WAIT_S`` for it.

        A hung store costs this wait, not the shutdown: the trading engine stops either way.
        """
        try:
            future = self.worker.submit(persistence.save_checkpoint, self.capture())
        except Exception as exc:
            logger.error("final checkpoint not submitted (%s)", type(exc).__name__)
            return
        if not await wait_future(future, SHUTDOWN_CHECKPOINT_WAIT_S):
            logger.error(
                "final checkpoint not saved within %.0f s; continuing shutdown",
                SHUTDOWN_CHECKPOINT_WAIT_S,
            )
        elif (final_exc := future.exception()) is not None:
            logger.error("final checkpoint failed (%s)", type(final_exc).__name__)

    def note_startup_failure(self) -> None:
        """The start-up checkpoint failed late: the next save that lands clears it."""
        self.startup_failed = True
        self._loop = asyncio.get_running_loop()

    def _saved_after_failure(self, future: Future[Any]) -> None:
        """Done-callback (worker thread): a save landed after the start-up one failed."""
        loop = self._loop
        if future.cancelled() or future.exception() is not None or loop is None:
            return
        try:
            loop.call_soon_threadsafe(self.clear_startup_failure)
        except RuntimeError:  # loop closed: shutting down
            logger.warning("failed start-up checkpoint block not cleared: loop closed")

    def clear_startup_failure(self) -> None:
        """A save landed: lift the block of the failed start-up checkpoint, once."""
        if not self.startup_failed:
            return
        self.startup_failed = False
        self._on_startup_saved()

    def mirror_restored_halt(self) -> None:
        """Carry the restored halt into the node status (both restore paths agree).

        ``restore`` writes it so every checkpoint taken before
        ``_run_loop`` keeps the halt (H19); ``_run_loop`` re-asserts it when no guard
        was built to own the state.
        """
        restored = self.restored_halt
        if restored is None:
            return
        self._status.state = NodeState.HALTED
        self._status.halt_reason = restored.reason
        self._status.error_message = restored.message
        self._status.updated_at = datetime.now(UTC)

    def restore(self) -> None:
        """Restore the risk state (and halt) of the previous session.

        The decision is :func:`vibe_quant.paper.lineage.resolve`: this trader's own
        latest checkpoint, the newest row of another trader on the same account
        (the risk source unless ``start_fresh``), the key rotation of the same venue
        + env, the liquidation watch merge and the halt precedence, all from the
        rows alone. Here the result is only applied: it fills the ``_restored_*``
        wiring, mirrors a restored halt into the node status (so a checkpoint taken
        before ``_run_loop`` keeps it, H19) and writes the one restore event. An
        unreadable row fails closed (blank risk, ERROR halt, status HALTED) and
        never raises.

        Positions and orders come from NautilusTrader's venue reconciliation
        (claimed via ``external_order_claims``); the checkpoint copy is only logged.
        """
        if self.persistence is None:
            return
        account = binance_account_id(self._config.binance)
        inheritance = lineage.resolve(
            self.persistence,
            self._config.trader_id,
            account,
            start_fresh=self._config.start_fresh,
            now=lambda: datetime.now(UTC),
        )
        self.restored_risk = inheritance.risk
        self.restored_halt = inheritance.halt
        self.risk_inherited_from = inheritance.risk_source
        self._liquidation.restored_watch = inheritance.watch
        self._liquidation.restored_watch_ms = inheritance.watch_ms
        self._adopt_ownership(inheritance.ownership)
        if inheritance.unreadable is not None:
            # Resolve failed closed (R18/R19): HALTED status, and the failure event below.
            assert inheritance.halt is not None
            self._status.state = NodeState.HALTED
            self._status.halt_reason = HaltReason.ERROR
            self._status.error_message = inheritance.halt.message
            self._status.updated_at = datetime.now(UTC)
        elif inheritance.halt is not None:
            self.mirror_restored_halt()
        # Base order: the event (its sorted(positions/orders) can raise on a corrupt
        # column) is built only AFTER risk, halt, watch and status are installed.
        if inheritance.restore_event is not None:
            self._journal.record(EventType.SIGNAL, inheritance.restore_event())
        if inheritance.log_restored is not None:
            inheritance.log_restored()


__all__ = ["SHUTDOWN_CHECKPOINT_WAIT_S", "Checkpoints"]
