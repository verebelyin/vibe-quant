"""Why new entries are paused, and which pause may be lifted without an operator.

Several checks can block entries at once: a failed warm-up, an unsaved start-up checkpoint, a
resume the operator still owes, a failing command channel, the venue check. ``EntryPause``
keeps the guard paused while one of them holds, keeps its text on the strongest one, and lifts
only the pause it set itself. A halt or an operator pause is never touched.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from vibe_quant.paper.command_channel import (
    CHECKPOINT_BLOCK_MESSAGE,
    RESUME_OWED_MESSAGE,
    CommandChannelHealth,
    block_message,
    guard_state_text,
)
from vibe_quant.paper.guard import WAITING_CLOSE_CANCELLED, GuardState

if TYPE_CHECKING:
    from collections.abc import Callable

    from vibe_quant.paper.guard import TradingGuard
    from vibe_quant.paper.node_status import NodeStatus

#: Moved out of the node: keep its logger name, so an operator's log filter stays valid.
logger = logging.getLogger("vibe_quant.paper.node")

#: Pause text once a released venue blocker leaves an independent (operator) pause.
VENUE_CHECK_VERIFIED_STILL_PAUSED = "venue config verified; still paused until an operator resumes"

_CANCELLED_NOTE = f"; {WAITING_CLOSE_CANCELLED}"


def split_cancelled_note(text: str) -> tuple[str, str]:
    """``(text without, note)``: a halt lift's B7b "waiting close was cancelled" suffix."""
    if text.endswith(_CANCELLED_NOTE):
        return text.removesuffix(_CANCELLED_NOTE), _CANCELLED_NOTE
    return text, ""


class EntryPause:
    """The entry blocks of one session and the guard pause that enforces them.

    Args:
        status: The node status; its ``venue_block`` is the venue check's own blocker.
        resume: The node's resume; it refuses without a fresh kill-switch read.
        commands_waiting: A claimed operator command has not run yet. No pause is lifted
            then, so entries never reopen ahead of a queued halt or kill.
    """

    def __init__(
        self,
        status: NodeStatus,
        *,
        guard: Callable[[], TradingGuard | None],
        resume: Callable[[], tuple[bool, str]],
        commands_waiting: Callable[[], bool],
    ) -> None:
        self._status = status
        self._guard = guard
        self._resume = resume
        self._commands_waiting = commands_waiting
        #: 3fg9d: consecutive failed command claims and who owns the entry block.
        self.channel = CommandChannelHealth()
        #: 1A: after a late start-up checkpoint failure entries stay blocked until an
        #: OPERATOR resume.
        self.resume_owed = False
        #: Set (text) once a handover top-up failed after the node runs: entries stay off
        #: until a restart. Its own flag - never the command channel's pause, which lifts.
        self.warmup_off: str | None = None

    def message(self) -> str | None:
        """The pause text a RUNNING transition is re-paused with, or None when none applies."""
        channel = self.channel
        if self.warmup_off is not None:
            return self.warmup_off
        if channel.checkpoint_blocking:
            return CHECKPOINT_BLOCK_MESSAGE
        if self.resume_owed:
            return RESUME_OWED_MESSAGE
        if channel.blocking:
            return block_message(channel.failures, channel.last_error)
        # 68m53: the venue blocker comes last, so every re-pause keeps it.
        return self._status.venue_block

    def block(self, message: str | None = None) -> bool:
        """Pause the guard for a failing channel; True when this call paused it.

        Only a RUNNING guard is paused, so a halt, an operator pause or a restored halt is
        never replaced. The channel owns the pause it set (``owns_pause``) and only that
        one may be lifted on recovery. ``message``: the pause text (default: the failing
        channel's). Idempotent; never raises.
        """
        guard = self._guard()
        channel = self.channel
        if guard is None:
            return False
        state: GuardState = guard.guard_state
        if state != GuardState.RUNNING:
            return False
        if message is None:
            # A RUNNING guard: whoever lifted the unsaved-checkpoint pause, it is gone.
            channel.checkpoint_blocking = False
            message = block_message(channel.failures, channel.last_error)
        try:
            paused = guard.pause(message)
        except Exception as exc:
            # The guard is PAUSED before its listener runs, so a raising state-change
            # write must not leave the pause unowned (never lifted).
            logger.error("command channel pause failed (%s)", type(exc).__name__)
            paused = guard.guard_state == GuardState.PAUSED
        if paused:
            channel.owns_pause = True
        return paused

    def after_block(self, blocked_now: bool) -> tuple[str, str]:
        """What became of new entries after a block attempt: (event value, alert words)."""
        guard = self._guard()
        guard_state: GuardState | None = guard.guard_state if guard is not None else None
        if blocked_now:
            return "blocked", "new entries blocked"
        if guard is None or guard_state == GuardState.RUNNING:
            # No guard, or the pause failed on a RUNNING one: say so, never claim a block.
            why = "no trading guard" if guard is None else "pause failed"
            return "not_blocked", f"new entries NOT blocked ({why})"
        state = guard_state_text(guard.guard_state, guard.halt_reason)
        return "already_blocked", f"entries already blocked ({state})"

    def lift(self) -> None:
        """Lift the pause this channel set once neither the channel nor the unsaved
        initial checkpoint still needs it (see ``CommandRunner``)."""
        channel = self.channel
        guard = self._guard()
        if not channel.owns_pause or guard is None:
            return
        if (
            channel.blocking
            or channel.checkpoint_blocking
            or self.resume_owed
            or self.warmup_off is not None
            or self._status.venue_block is not None
            or self._commands_waiting()
        ):
            return
        state: GuardState = guard.guard_state
        if state == GuardState.PAUSED:
            ok, _text = self._resume()
            if ok:
                channel.owns_pause = False
        elif state == GuardState.RUNNING:
            channel.owns_pause = False

    def retell(self, released: str | None = None) -> None:
        """Keep a PAUSED guard's text on the strongest live entry blocker (R9).

        ``released``: the text of a blocker that just cleared. When no blocker holds and
        the guard still shows it (any ``"venue "`` text for a venue release), the text
        says it cleared and an operator resume is still needed. Never touches a halt,
        ``owns_pause`` or the state; never raises.
        """
        try:
            guard = self._guard()
            if guard is None or guard.guard_state != GuardState.PAUSED:
                return
            # B7b: a lift's "waiting close was cancelled" stays beside any blocker text.
            current, note = split_cancelled_note(guard.message)
            text = self.message()
            if text is None:
                if released is None:
                    return
                venue = released.startswith("venue ")
                if current != released and not (venue and current.startswith("venue ")):
                    return
                text = (
                    VENUE_CHECK_VERIFIED_STILL_PAUSED
                    if venue
                    else f"{released} cleared; still paused until an operator resumes"
                )
            text += note
            if guard.message == text:
                # Nothing to retell: keep the status text (R42b's timeout text, N13).
                return
            if guard.set_pause_message(text):
                self._status.error_message = text
                self._status.updated_at = datetime.now(UTC)
        except Exception as exc:
            logger.error("pause retell failed (%s)", type(exc).__name__)

    def checkpoint_saved(self) -> None:
        """Lift the block of the failed start-up checkpoint; the guard stays PAUSED."""
        self.channel.checkpoint_blocking = False
        self.channel.owns_pause = False  # only an operator resume lifts it now
        guard = self._guard()
        # The pause text must stay true: the checkpoint is saved, the resume is owed.
        owed = self.resume_owed
        if owed and guard is not None and guard.set_pause_message(RESUME_OWED_MESSAGE):
            self._status.error_message = RESUME_OWED_MESSAGE
            self._status.updated_at = datetime.now(UTC)
        self.retell(released=CHECKPOINT_BLOCK_MESSAGE)


__all__ = ["VENUE_CHECK_VERIFIED_STILL_PAUSED", "EntryPause", "split_cancelled_note"]
