"""What a paper session says about itself: its state and the status a checkpoint stores."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vibe_quant.paper.guard import HaltReason


class NodeState(StrEnum):
    """State of the paper trading node."""

    INITIALIZING = "initializing"
    RUNNING = "running"
    PAUSED = "paused"
    HALTED = "halted"
    STOPPED = "stopped"
    ERROR = "error"


@dataclass
class NodeStatus:
    """Current status of the paper trading node.

    Attributes:
        venue_block: Why the venue config check blocks new entries (68m53), shown
            beside ``error_message`` (``shown_message``); no writer of
            ``error_message`` carries it. ``to_dict`` stores the composed text as
            ``error_message`` and the raw one as ``halt_message`` (the restore's input).
        notice: Info lines shown beside them (opspt P2: a restart cleared a stale bot
            record); never part of ``halt_message``.
    """

    state: NodeState = NodeState.INITIALIZING
    started_at: datetime | None = None
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    halt_reason: HaltReason | None = None
    error_message: str | None = None
    positions: int = 0
    daily_pnl: float = 0.0
    total_pnl: float = 0.0
    trades_today: int = 0
    consecutive_losses: int = 0
    venue_block: str | None = None
    notice: str | None = None

    def shown_message(self) -> str | None:
        """The status text: ``error_message``, the venue blocker and the notice (F2)."""
        parts = [self.error_message] if self.error_message else []
        if self.venue_block and self.venue_block != self.error_message:
            parts.append(self.venue_block)
        if self.notice:
            parts.append(self.notice)
        return " | ".join(parts) if parts else self.error_message

    def to_dict(self) -> dict[str, str | int | float | None]:
        """Convert to dictionary for storage/serialization."""
        return {
            "state": self.state.value,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "updated_at": self.updated_at.isoformat(),
            "halt_reason": self.halt_reason.value if self.halt_reason else None,
            "error_message": self.shown_message(),
            # 68m53: the raw halt text, for the restart restore (never the venue blocker).
            "halt_message": self.error_message,
            "positions": self.positions,
            "daily_pnl": round(self.daily_pnl, 2),
            "total_pnl": round(self.total_pnl, 2),
            "trades_today": self.trades_today,
            "consecutive_losses": self.consecutive_losses,
        }


__all__ = ["NodeState", "NodeStatus"]
