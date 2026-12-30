"""The words of the paper node's operator alerts: trades, holds, halts and stop states.

Pure text: every function gets the facts it words as arguments, reads at most the NT cache it
is given, and never sends, records or orders anything.
"""

from __future__ import annotations

import html
import logging
from datetime import UTC
from decimal import Decimal
from typing import TYPE_CHECKING, Any

from vibe_quant.paper.guard import FLATTEN_DEFERRED, HOLD_FLATTEN_NOT_SENT
from vibe_quant.paper.venue_config import bounded_alert_detail

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from datetime import datetime

    from vibe_quant.paper.guard import HaltReason
    from vibe_quant.paper.venue_config import VenuePosition

#: Moved out of the node: keep its logger name, so an operator's log filter stays valid.
logger = logging.getLogger("vibe_quant.paper.node")

#: Order types the HOLD alert counts as a stop resting on Binance.
_STOP_ORDER_TYPES = frozenset({"STOP_MARKET", "STOP_LIMIT", "TRAILING_STOP_MARKET"})

#: 3ljxh: direction -> (open emoji, arrow emoji) for the human-friendly trade texts.
_DIRECTION_EMOJI = {"LONG": ("🟢", "📈"), "SHORT": ("🔴", "📉")}

#: 3ljxh: exit reason -> the text shown in the close alert (fallback: ``❔ <reason>``).
_EXIT_REASON_TEXT = {
    "stop_loss": "🛑 stop loss hit",
    "take_profit": "🎯 take profit hit",
    "signal": "📊 strategy signal",
    "halt_or_close_all": "⏹️ closed by halt",
}

#: The three protection states of an exposed position in the HOLD alert (B3).
STOP_RESTING = "stop resting"
STOP_UNCONFIRMED = "stop unconfirmed"
NO_STOP = "NO STOP"

#: opspt R34: chars of the mismatch detail and of the position list in the HOLD alert.
HOLD_DETAIL_MAX_CHARS = 1_000

#: B6: the whole HOLD text after HTML escaping; Telegram's 4,096 minus room for the
#: "🚨 CIRCUIT BREAKER · HH:MM:SS UTC" header line.
HOLD_ALERT_MAX_CHARS = 4_000


def signed(value: float, decimals: int = 2) -> str:
    """A number with an explicit sign; negatives use U+2212 MINUS SIGN (Telegram-friendly)."""
    sign = "+" if value >= 0 else "−"
    return f"{sign}{abs(value):.{decimals}f}"


def amount_text(amount: Decimal | None) -> str:
    """``long 1.000`` / ``short 2.000`` / ``flat``; ``not read`` for None."""
    if amount is None:
        return "not read"
    if amount == 0:
        return "flat"
    return f"{'long' if amount > 0 else 'short'} {abs(amount)}"


def _stop_protection(orders: list[Any], amount: Decimal, stale: bool) -> str:
    """The stop state of an exposed position (``amount``: signed), by the bot's records.

    ``NO STOP`` only when the bot knows of no open reduce-only stop on the exit side
    (none was sent, or every one is closed). ``stop resting`` only for such a stop that
    Binance ACCEPTED (venue order id known) covering the whole position, while the
    records agree with Binance. Any other open exit-side stop (submitted, pending
    cancel/update, triggered, too small, or records known to be stale) is
    ``stop unconfirmed``.
    """
    from nautilus_trader.model.enums import OrderSide, OrderStatus

    exit_side = OrderSide.SELL if amount > 0 else OrderSide.BUY
    legs = [
        o
        for o in orders
        if o.is_reduce_only and o.order_type.name in _STOP_ORDER_TYPES and o.side == exit_side
    ]
    if not legs:
        return NO_STOP
    if not stale and any(
        o.status == OrderStatus.ACCEPTED
        and o.venue_order_id is not None
        and Decimal(str(o.quantity)) >= abs(amount)
        for o in legs
    ):
        return STOP_RESTING
    return STOP_UNCONFIRMED


def _unknown_part(position: Any) -> str:
    """A venue position the session does not trade: ``SOLUSDT Binance long 3.5 (not
    traded by this session)`` or ``BTCUSDT Binance long 0.010 (hedge-mode LONG row)``."""
    why = (
        "not traded by this session"
        if position.side == "BOTH"
        else f"hedge-mode {position.side} row"
    )
    return f"{position.symbol} Binance {amount_text(position.amount)} ({why})"


def side_amount(amount: Decimal) -> str:
    """``1.000 long`` / ``0.5 short`` (a signed net, never 0)."""
    return f"{abs(amount)} {'long' if amount > 0 else 'short'}"


def foreign_order_text(cid: str, side: str, quantity: object, symbol: str) -> str:
    """The hold text of an order on a bot coin the bot did not place (opspt P2)."""
    return (
        f"foreign order {cid} {side} {quantity} on {symbol}: the bot did not place it (a "
        "hand trade, or Binance's own such as a liquidation) and will not close, cancel or "
        "adopt it; cancel or close it by hand on Binance, then restart"
    )


def unknown_record_text(drifts: Mapping[str, tuple[Decimal, Decimal]]) -> str:
    """The plain words of a drift with no saved ownership record (user Q8=A)."""
    parts = ", ".join(
        f"{symbol} {side_amount(venue) if venue else 'flat'} on Binance, bot record "
        f"{side_amount(bot) if bot else 'none'}"
        for symbol, (venue, bot) in drifts.items()
    )
    which = "it" if len(drifts) == 1 else "each"
    return (
        f" (the bot has no saved record of which positions it opened: {parts}; "
        f"close {which} by hand on Binance, then restart)"
    )


def _order_kind(order_type: str) -> str:
    """Plain words for an order type (``STOP_MARKET`` -> ``stop-loss``)."""
    kind = order_type.upper()
    if "TRAILING" in kind:
        return "trailing-stop"
    if "TAKE_PROFIT" in kind or "IF_TOUCHED" in kind:
        return "take-profit"
    if "STOP" in kind:
        return "stop-loss"
    if "LIMIT" in kind:
        return "limit"
    return ""


def leftover_text(symbol: str, venue: Decimal, bot: Decimal, orders: Mapping[str, str]) -> str:
    """R2: plain words for a drift on a coin where the bot's own orders still rest: what
    rests and the hand action that clears the hold (``orders``: client id -> type)."""
    names = ", ".join(
        f"{_order_kind(kind) + ' ' if _order_kind(kind) else ''}order {cid}"
        for cid, kind in orders.items()
    )
    one = len(orders) == 1
    close = "" if venue == 0 else "close the position and "
    return (
        f" ({symbol}: Binance {side_amount(venue) if venue else 'flat'}, bot record "
        f"{side_amount(bot) if bot else 'none'}; the bot's {names} still "
        f"{'rests' if one else 'rest'} on Binance: {close}cancel {'it' if one else 'them'} "
        "by hand on Binance, then restart)"
    )


def hold_report(
    guard: Any,
    venue: Mapping[str, Decimal] | None,
    bot: Mapping[str, Decimal] | None,
    unknown: Sequence[Any] = (),
) -> tuple[str, dict[str, list[str]] | None]:
    """The HOLD alert's position list and the exposed positions per stop state other
    than resting (``{NO_STOP: ["BTCUSDT long 1.000"], STOP_UNCONFIRMED: [...]}``);
    never raises.

    One part per symbol with a position on Binance (``venue``, the triggering reading)
    or in the bot's records (``bot`` when the check compared amounts, else NT's open
    positions): both amounts and, for the exposed side (Binance's, or the bot's when
    Binance was not read), its stop state. Then every ``unknown`` venue position
    (another symbol, or a hedge-mode row): ``stop unconfirmed``, the bot has no records
    of it. On a failure: ``("open positions unknown (<Class>)", None)``.
    """
    try:
        cache = guard.cache
        records: dict[str, Decimal] = {}
        for position in cache.positions_open():
            qty = Decimal(str(position.quantity))
            records[symbol_of(position.instrument_id)] = qty if position.is_long else -qty
        if bot is not None:
            records.update(bot)
        orders: dict[str, list[Any]] = {}
        for order in cache.orders():
            if not order.is_closed:
                orders.setdefault(symbol_of(order.instrument_id), []).append(order)
        read = venue or {}
        parts: list[str] = []
        exposed_by: dict[str, list[str]] = {NO_STOP: [], STOP_UNCONFIRMED: []}
        for symbol in sorted(set(records) | set(read)):
            held = read.get(symbol) if venue is not None else None
            booked = records.get(symbol, Decimal(0))
            exposed = booked if held is None else held
            if exposed == 0 and booked == 0:
                continue
            part = f"{symbol} Binance {amount_text(held)}, bot {amount_text(booked)}"
            if exposed != 0:
                stale = held is not None and held != booked
                stop = _stop_protection(orders.get(symbol, []), exposed, stale)
                part += f", {stop}"
                if stop != STOP_RESTING:
                    exposed_by[stop].append(f"{symbol} {amount_text(exposed)}")
            parts.append(part)
        for position in unknown:
            parts.append(f"{_unknown_part(position)}, {STOP_UNCONFIRMED}")
            exposed_by[STOP_UNCONFIRMED].append(f"{position.symbol} {amount_text(position.amount)}")
    except Exception as exc:
        logger.error("hold alert position list failed (%s)", type(exc).__name__)
        return f"open positions unknown ({type(exc).__name__})", None
    return "; ".join(parts) or "no open positions", exposed_by


def hold_action(exposed_by: dict[str, list[str]] | None, names_limit: int | None = None) -> str:
    """The HOLD alert's plain action: protect by hand only what the bot knows has NO
    STOP; check (never blindly add) an unconfirmed stop; with no list, check all. Both
    action kinds always stay; ``names_limit`` cuts each name list to a sample plus
    "+N more" (None = every name, for the status)."""
    if exposed_by is None:
        return (
            "Positions unknown: check every position and its stop on Binance before adding "
            "or changing one, then restart."
        )
    lines: list[str] = []
    for state, template in (
        (NO_STOP, "NO STOP on Binance for {names}: protect {which} by hand on Binance"),
        (
            STOP_UNCONFIRMED,
            "Stop unconfirmed for {names}: check {which} stop on Binance before adding or "
            "changing one",
        ),
    ):
        exposed = exposed_by.get(state) or []
        if exposed:
            names = ", ".join(exposed)
            if names_limit is not None:
                names = bounded_alert_detail(names, names_limit)
            if state == NO_STOP:
                which = "it" if len(exposed) == 1 else "each"
            else:
                which = "its" if len(exposed) == 1 else "each"
            lines.append(template.format(names=names, which=which) + ", then restart.")
    return " ".join(lines) or "Check Binance, then restart."


def utc_text(moment: datetime) -> str:
    """``YYYY-MM-DD HH:MM:SS UTC`` for operator alerts."""
    return moment.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def symbol_of(instrument_id: Any) -> str:
    """The instrument symbol without its venue suffix (``BTCUSDT-PERP.BINANCE`` -> ``BTCUSDT``)."""
    return str(instrument_id).split(".")[0].removesuffix("-PERP")


def trade_open_message(event: Any, cache: Any, leverage: int, label: str) -> str:
    """The exact entry text: size, leverage, entry and the strategy's SL/TP."""
    symbol = symbol_of(event.instrument_id)
    direction = "LONG" if event.side.name == "LONG" else "SHORT"
    head, arrow = _DIRECTION_EMOJI[direction]
    quantity = float(event.quantity)
    entry = float(event.avg_px_open)
    stop, take = _protective_levels(cache, event.instrument_id)
    return "\n".join(
        [
            f"{head} OPENED {direction} {arrow} {symbol}",
            f"💰 Size: {quantity} {_base_asset(cache, event.instrument_id, symbol)}"
            f" (≈ ${quantity * entry:,.2f})",
            f"⚡ Leverage: {leverage}x",
            f"🎯 Entry: {_alert_price(cache, event.instrument_id, entry)}",
            f"🛑 Stop: {_level_text(cache, event.instrument_id, stop, entry)}",
            f"✅ Target: {_level_text(cache, event.instrument_id, take, entry)}",
            label,
        ]
    )


def trade_close_message(
    event: Any, net: float, commissions: float, exit_reason: str, cache: Any, label: str
) -> str:
    """The exact exit text: outcome, net P&L, exit price/reason and held time.

    A NT ``PositionClosed.side`` is always FLAT, so the closed direction comes from
    ``event.entry`` (the entry order side): BUY -> LONG, SELL -> SHORT.
    """
    symbol = symbol_of(event.instrument_id)
    direction = "LONG" if event.entry.name == "BUY" else "SHORT"
    arrow = _DIRECTION_EMOJI[direction][1]
    pos = cache.position(event.position_id) if cache is not None else None
    entry = float(pos.avg_px_open) if pos is not None else None
    entry_text = _alert_price(cache, event.instrument_id, entry) if entry is not None else "unknown"
    exit_price = _alert_price(cache, event.instrument_id, float(event.avg_px_close))
    # PositionClosed.quantity is 0 (the position is flat); peak_qty is the size held.
    pnl_line = pnl_text(net, entry, float(event.peak_qty))
    reason_text = _EXIT_REASON_TEXT.get(exit_reason, f"❔ {exit_reason}")
    return "\n".join(
        [
            f"{'✅' if net >= 0 else '❌'} CLOSED {direction} {arrow} {symbol} ·"
            f" {'WIN' if net >= 0 else 'LOSS'}",
            pnl_line,
            f"🚪 Exit: {exit_price} · {reason_text}",
            f"🎯 Entry: {entry_text}",
            f"⏱️ Held: {_held_text(event.duration_ns)}",
            f"💸 Fees: {commissions:.2f} USDT",
            label,
        ]
    )


def pnl_text(net: float, entry: float | None, quantity: float) -> str:
    """The P&L line: signed net USDT, plus the signed % of entry notional when known."""
    arm = "📈" if net >= 0 else "📉"
    amount = signed(net)
    # vgjcg: a 0 notional (peak_qty 0, or a zero entry) has no percentage to show.
    # Dividing raised inside the alert task and dropped the whole CLOSE message.
    if entry is None or quantity * entry == 0:
        return f"{arm} P&L: {amount} USDT"
    percent = net / (quantity * entry) * 100
    return f"{arm} P&L: {amount} USDT ({signed(percent)}%)"


def _held_text(duration_ns: int) -> str:
    """Format a position's lifetime: ``<h>h <mm>m`` >= 1 h, ``<m>m <ss>s`` >= 1 min, else ``<s>s``."""
    total_s = duration_ns // 1_000_000_000
    hours, remainder = divmod(total_s, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours >= 1:
        return f"{hours}h {minutes:02d}m"
    if minutes >= 1:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def _base_asset(cache: Any, instrument_id: Any, symbol: str) -> str:
    """The instrument's base currency, else the symbol minus a USDT/USDC quote suffix."""
    if cache is not None:
        instrument = cache.instrument(instrument_id)
        base = getattr(instrument, "base_currency", None)
        if base is not None:
            return str(base)
    for quote in ("USDT", "USDC"):
        if symbol.endswith(quote):
            return symbol[: -len(quote)]
    return symbol


def _level_text(cache: Any, instrument_id: Any, level: float | None, entry: float) -> str:
    """``<price> (±x.xx%)`` for a protective level, or ``none placed``."""
    if level is None:
        return "none placed"
    price = _alert_price(cache, instrument_id, level)
    return f"{price} ({signed((level / entry - 1) * 100)}%)"


def session_label(trader_id: str, testnet: bool) -> str:
    """The trailing line: the trader id and whether the venue is testnet or live."""
    env = "🧪 testnet" if testnet else "💵 LIVE"
    return f"🤖 {trader_id} · {env}"


def _protective_levels(cache: Any, instrument_id: Any) -> tuple[float | None, float | None]:
    """(stop, take) prices for the instrument's open reduce-only orders.

    Stop = STOP_MARKET/STOP_LIMIT trigger price, take-profit = LIMIT price. Missing
    on either side is ``None``.
    """
    stop: float | None = None
    take: float | None = None
    if cache is not None:
        orders = list(cache.orders_open(instrument_id=instrument_id)) + list(
            cache.orders_inflight(instrument_id=instrument_id)
        )
        for order in orders:
            if not getattr(order, "is_reduce_only", False):
                continue
            name = order.order_type.name
            if stop is None and name in ("STOP_MARKET", "STOP_LIMIT"):
                stop = float(order.trigger_price)
            elif take is None and name == "LIMIT":
                take = float(order.price)
    return (stop, take)


def _alert_price(cache: Any, instrument_id: Any, value: float) -> str:
    """Format ``value`` at the instrument's price precision with thousands separators."""
    precision = None
    if cache is not None:
        instrument = cache.instrument(instrument_id)
        if instrument is not None:
            precision = getattr(instrument, "price_precision", None)
    if isinstance(precision, int):
        return f"{value:,.{precision}f}"
    return str(value)


def exit_reason_of(order: Any) -> str:
    if order is None:
        return "unknown"
    tags = order.tags or []
    if "MARKET_EXIT" in tags:
        return "halt_or_close_all"
    type_name = order.order_type.name
    if order.is_reduce_only and type_name in ("STOP_MARKET", "STOP_LIMIT"):
        return "stop_loss"
    if order.is_reduce_only and type_name == "LIMIT":
        return "take_profit"
    return "signal"


def halt_alert_text(reason: HaltReason, message: str, metrics: dict[str, object]) -> str:
    text = f"HALT ({reason.value}): {message}"
    if metrics.get("flatten") == HOLD_FLATTEN_NOT_SENT:
        text += "; positions NOT closed (venue hold: the bot sends nothing until restart)"
    elif metrics.get("flatten") == FLATTEN_DEFERRED:
        text += f"; positions not closed yet: {FLATTEN_DEFERRED}"
    return text


def hold_stops_text(exposed_by: dict[str, list[str]] | None) -> str:
    """RO-R1: the bot's own positions without a resting stop, in the latch's words
    (NO STOP / stop unconfirmed, by the bot's records)."""
    if exposed_by is None:
        return "Bot positions unknown: check every position's stop on Binance. "
    parts = [f"{state}: {', '.join(names)}" for state, names in exposed_by.items() if names]
    return (
        "Bot positions without a resting stop (per the bot's records): "
        f"{'; '.join(parts) or 'none'}. "
    )


def unreadable_action(unreadable: Sequence[str], session: Sequence[str]) -> str:
    """#8044 R-W3: the hand action for open-order rows the bot cannot read."""
    if not unreadable:
        return ""
    symbols = set(unreadable)
    if "" in symbols:  # a row naming no symbol: any session coin
        symbols = set(session) | (symbols - {""})
    names = ", ".join(sorted(symbols)) or "every bot coin"
    return (
        f"Binance shows an open order on {names} the bot cannot read: check {names} open "
        "orders on Binance and cancel any you do not recognise; the hold clears at the "
        "next agreeing check. "
    )


def hold_alert_text(
    trader_id: str,
    guard: Any,
    message: str,
    venue: Mapping[str, Decimal] | None = None,
    bot: Mapping[str, Decimal] | None = None,
    unknown: Sequence[VenuePosition] = (),
) -> tuple[str, str]:
    """The one HOLD alert of a latch (R34): what disagrees, what is not sent and what
    may still execute, per position Binance vs the bot with its stop state (stop
    resting / stop unconfirmed / NO STOP, B3), and the plain action. Returns
    the text and the action with every name, which the status shows."""
    positions, exposed_by = hold_report(guard, venue, bot, unknown)
    source = (
        "Binance as read by the check that froze it"
        if venue is not None
        else "Binance positions not read by this check"
    )
    action = hold_action(exposed_by)  # every name: the status keeps all

    def compose(limit: int) -> str:
        return (
            f"HOLD paper {trader_id}: frozen until restart: bot records and "
            f"Binance disagree: {bounded_alert_detail(message, limit)}. "
            "Not sent: nothing more goes to Binance (no exits, closes, cancels or stop "
            "changes) until restart. Already sent before the hold: those orders and "
            "cancels may still execute on Binance. Stop/target orders already on Binance "
            f"stay. Positions ({source}; stops per the bot's records): "
            f"{bounded_alert_detail(positions, limit)}. {hold_action(exposed_by, limit)}"
        )

    # B6: the WHOLE text, as Telegram receives it (HTML-escaped), fits one message;
    # every part shrinks together, both action kinds stay.
    limit = HOLD_DETAIL_MAX_CHARS
    text = compose(limit)
    while len(html.escape(text, quote=False)) > HOLD_ALERT_MAX_CHARS and limit > 120:
        limit = limit * 4 // 5
        text = compose(limit)
    return text, action


__all__ = [
    "HOLD_ALERT_MAX_CHARS",
    "NO_STOP",
    "amount_text",
    "exit_reason_of",
    "foreign_order_text",
    "halt_alert_text",
    "hold_action",
    "hold_alert_text",
    "hold_report",
    "hold_stops_text",
    "leftover_text",
    "pnl_text",
    "session_label",
    "side_amount",
    "signed",
    "symbol_of",
    "trade_close_message",
    "trade_open_message",
    "unknown_record_text",
    "unreadable_action",
    "utc_text",
]
