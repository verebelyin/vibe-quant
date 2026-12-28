"""Event types and dataclasses for structured event logging.

Provides typed events for backtest tracking: signals, orders, fills, positions,
risk checks, funding, and liquidations. All events serialize to JSON for
queryable JSONL logs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum


class EventType(StrEnum):
    """Backtest event types for structured logging."""

    SIGNAL = "SIGNAL"
    ORDER = "ORDER"
    FILL = "FILL"
    POSITION_OPEN = "POSITION_OPEN"
    POSITION_CLOSE = "POSITION_CLOSE"
    RISK_CHECK = "RISK_CHECK"
    LIQUIDATION = "LIQUIDATION"
    LIFECYCLE = "LIFECYCLE"


@dataclass
class Event:
    """Base event for structured logging.

    All events include strategy context for traceability. Subclasses add
    event-specific payloads in the `data` dict.

    Attributes:
        timestamp: When event occurred (UTC).
    """

    timestamp: datetime
    event_type: EventType
    run_id: str
    strategy_name: str
    data: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        """Convert event to dictionary for JSON serialization.

        Field names match SPEC.md: ts, event, strategy.
        """
        return {
            "ts": self.timestamp.isoformat(),
            "event": self.event_type.value,
            "run_id": self.run_id,
            "strategy": self.strategy_name,
            "data": self.data,
        }


@dataclass
class PositionOpenEvent(Event):
    """Position opened event.

    Attributes:
        position_id: Unique position identifier.
        symbol: Instrument symbol.
        side: Position side ('LONG' or 'SHORT').
        quantity: Position size.
        entry_price: Average entry price.
        leverage: Leverage used.
    """

    position_id: str = ""
    symbol: str = ""
    side: str = ""
    quantity: float = 0.0
    entry_price: float = 0.0
    leverage: int = 1

    def __post_init__(self) -> None:
        self.event_type = EventType.POSITION_OPEN
        self.data = {
            "position_id": self.position_id,
            "symbol": self.symbol,
            "side": self.side,
            "quantity": self.quantity,
            "entry_price": self.entry_price,
            "leverage": self.leverage,
        }


@dataclass
class PositionCloseEvent(Event):
    """Position closed event.

    Attributes:
        position_id: Position that was closed.
        symbol: Instrument symbol.
        exit_price: Exit price.
        gross_pnl: PnL before fees.
        net_pnl: PnL after fees.
        exit_reason: Why position was closed.
    """

    position_id: str = ""
    symbol: str = ""
    exit_price: float = 0.0
    gross_pnl: float = 0.0
    net_pnl: float = 0.0
    exit_reason: str = ""

    def __post_init__(self) -> None:
        self.event_type = EventType.POSITION_CLOSE
        self.data = {
            "position_id": self.position_id,
            "symbol": self.symbol,
            "exit_price": self.exit_price,
            "gross_pnl": self.gross_pnl,
            "net_pnl": self.net_pnl,
            "exit_reason": self.exit_reason,
        }


_LIQUIDATION_OPTIONAL_FIELDS: tuple[str, ...] = (
    "ts_ns",
    "mode",
    "mark_price",
    "clearance_fee",
    "margin_balance",
    "maintenance_margin",
)


@dataclass
class LiquidationEvent(Event):
    """Liquidation event.

    Attributes:
        position_id: Liquidated position.
        symbol: Instrument symbol.
        liquidation_price: Price at liquidation.
        quantity: Quantity liquidated.
        loss: Total loss from liquidation.
        ts_ns: Liquidation timestamp (ns); optional.
        mode: "isolated" or "cross"; optional.
        mark_price: Trigger extreme of the mark bar (low for longs, high for shorts); optional.
        clearance_fee: Clearance fee the venue took; optional.
        margin_balance: Position (isolated) / account (cross) margin balance at the trigger;
            optional.
        maintenance_margin: Maintenance margin at the trigger; optional.

    The optional fields appear in ``data`` only when set, so events written before they
    existed serialise and parse unchanged.
    """

    position_id: str = ""
    symbol: str = ""
    liquidation_price: float = 0.0
    quantity: float = 0.0
    loss: float = 0.0
    ts_ns: int | None = None
    mode: str | None = None
    mark_price: float | None = None
    clearance_fee: float | None = None
    margin_balance: float | None = None
    maintenance_margin: float | None = None

    def __post_init__(self) -> None:
        self.event_type = EventType.LIQUIDATION
        self.data = {
            "position_id": self.position_id,
            "symbol": self.symbol,
            "liquidation_price": self.liquidation_price,
            "quantity": self.quantity,
            "loss": self.loss,
        }
        for name in _LIQUIDATION_OPTIONAL_FIELDS:
            value = getattr(self, name)
            if value is not None:
                self.data[name] = value


_EVENT_TYPE_TO_CLASS: dict[EventType, type[Event]] = {
    EventType.POSITION_OPEN: PositionOpenEvent,
    EventType.POSITION_CLOSE: PositionCloseEvent,
    EventType.LIQUIDATION: LiquidationEvent,
}

_EVENT_SUBCLASS_FIELDS: dict[EventType, tuple[str, ...]] = {
    EventType.POSITION_OPEN: (
        "position_id",
        "symbol",
        "side",
        "quantity",
        "entry_price",
        "leverage",
    ),
    EventType.POSITION_CLOSE: (
        "position_id",
        "symbol",
        "exit_price",
        "gross_pnl",
        "net_pnl",
        "exit_reason",
    ),
    EventType.LIQUIDATION: (
        "position_id",
        "symbol",
        "liquidation_price",
        "quantity",
        "loss",
        "ts_ns",
        "mode",
        "mark_price",
        "clearance_fee",
        "margin_balance",
        "maintenance_margin",
    ),
}


def create_event(
    event_type: EventType,
    run_id: str,
    strategy_name: str,
    data: dict[str, object],
    timestamp: datetime | None = None,
) -> Event:
    """Factory function to create typed events.

    Maps event_type to the appropriate Event subclass and populates
    subclass-specific fields from the data dict. Falls back to base
    Event for LIFECYCLE or unknown types.
    """
    if timestamp is None:
        timestamp = datetime.now(UTC)

    base_kwargs: dict[str, object] = {
        "timestamp": timestamp,
        "event_type": event_type,
        "run_id": run_id,
        "strategy_name": strategy_name,
    }

    cls = _EVENT_TYPE_TO_CLASS.get(event_type)
    if cls is None:
        # LIFECYCLE or unknown types fall back to base Event
        return Event(
            timestamp=timestamp,
            event_type=event_type,
            run_id=run_id,
            strategy_name=strategy_name,
            data=data,
        )

    subclass_fields = _EVENT_SUBCLASS_FIELDS.get(event_type, ())
    subclass_kwargs: dict[str, object] = {}
    for field_name in subclass_fields:
        if field_name in data:
            subclass_kwargs[field_name] = data[field_name]

    return cls(**base_kwargs, **subclass_kwargs)  # type: ignore[arg-type]


__all__ = [
    "EventType",
    "Event",
    "PositionOpenEvent",
    "PositionCloseEvent",
    "LiquidationEvent",
    "create_event",
]
