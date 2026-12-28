"""The guard keeps closing a stopped strategy's open position and tells the operator when
closes keep being refused; an entry never goes out while an old reduce-only order of the
same strategy is still on the coin (bead vibe-quant-wmltk).

Everything runs on a live offline node (tests/unit/test_paper_wire_gate.py harness): the
REAL Binance execution client under the wire gate, a fake transport that refuses every
write unless ``_healthy_venue`` takes reduce-only orders."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import httpx
import msgspec
import pytest
from nautilus_trader.common.component import TimeEvent
from nautilus_trader.core.uuid import UUID4
from nautilus_trader.model.enums import OrderSide, OrderStatus, OrderType
from nautilus_trader.model.events import OrderCancelRejected, OrderPendingCancel
from nautilus_trader.model.identifiers import StrategyId, TradeId
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.test_kit.stubs.events import TestEventStubs
from nautilus_trader.test_kit.stubs.execution import TestExecStubs
from nautilus_trader.trading.strategy import Strategy, StrategyConfig

from tests.unit import test_paper_wire_gate as w
from tests.unit.test_audit_paper_node import seeded as seeded  # noqa: F401  # fixture
from tests.unit.test_paper_wire_gate import (  # noqa: F401  # autouse: requests reach the fake
    _real_send_to_fake_transport,
)
from vibe_quant.alerts import telegram as telegram_mod
from vibe_quant.alerts.telegram import TelegramBot, TelegramConfig
from vibe_quant.data.catalog import create_instrument
from vibe_quant.paper.guard import GATE_DENIAL_PREFIX, HaltReason


class _Warnings(w._HoldListener):
    """The harness listener that also records every operator warning."""

    def __init__(self, live: w._Live) -> None:
        super().__init__(live)
        self.warnings: list[str] = []

    def on_warning(self, message: str) -> None:
        self.warnings.append(message)


def _stays_stopped() -> Strategy:
    """The compiled strategy whose own ``on_stop`` sends nothing: it stopped while its
    position stayed open (its stop-time close was refused, or it stopped on an error)."""
    compiled = w._compiled()

    class StaysStopped(type(compiled)):  # type: ignore[misc]
        def on_stop(self) -> None:
            pass

    return StaysStopped(config=compiled.config)


def _with_exit_attempts(attempts: int) -> Strategy:
    compiled = w._compiled()
    config = msgspec.structs.replace(compiled.config, market_exit_max_attempts=attempts)
    return type(compiled)(config=config)


def _closes(live: w._Live) -> list[Any]:
    """Every reduce-only MARKET order of the session, oldest first."""
    return [
        o
        for o in live.kernel.cache.orders()
        if o.order_type == OrderType.MARKET and o.is_reduce_only
    ]


def _alive(live: w._Live) -> int:
    return sum(1 for o in _closes(live) if not o.is_closed)


def _positions(live: w._Live) -> list[str]:
    return [f"{p.side.name} {p.quantity}" for p in live.kernel.cache.positions_open()]


def _fill(live: w._Live, order: Any, qty: str, trade: str) -> None:
    kernel = live.kernel
    open_positions = kernel.cache.positions_open()
    kernel.exec_engine.process(
        TestEventStubs.order_filled(
            order,
            instrument=kernel.cache.instrument(live.iid),
            account_id=w._ACCOUNT,
            venue_order_id=order.venue_order_id,
            trade_id=TradeId(trade),
            position_id=open_positions[0].id if open_positions else None,
            last_qty=Quantity.from_str(qty),
            last_px=Price.from_str("10000.0"),
        )
    )


async def _late_fill(live: w._Live, side: OrderSide, qty: str, trade: str) -> None:
    """An entry of the (stopped) strategy fills after it stopped: its cancel was refused
    or late, so the venue still had it."""
    entry = live.accepted(
        live.strategy.order_factory.market(live.iid, side, Quantity.from_str(qty))
    )
    _fill(live, entry, qty, trade)
    await live.drain()


async def _tick(live: w._Live, times: int = 1) -> None:
    assert live.guard is not None
    for _ in range(times):
        live.guard._on_tick(None)
        await live.drain()


def _listen(live: w._Live) -> _Warnings:
    assert live.guard is not None
    listener = _Warnings(live)
    live.guard._listener = listener
    return listener


def _refused(listener: _Warnings) -> list[str]:
    return [m for m in listener.warnings if "refused 3 closes" in m]


async def _stopped_after_refused_close(live: w._Live, flatten: str) -> None:
    """Stop the strategy on its open position, request a flatten, and let Binance refuse
    that first close."""
    assert live.guard is not None
    live.strategy.stop()
    await live.drain()
    if flatten == "close_all":
        assert live.guard.close_all().errors == []
    else:
        assert live.guard.halt(HaltReason.MANUAL, "offline test")
    await live.drain()
    assert [o.status for o in _closes(live)] == [OrderStatus.REJECTED]


# ------------------------------------------------- R1: a refused close of a stopped strategy


@pytest.mark.parametrize("flatten", ["close_all", "manual_halt"])
async def test_refused_close_of_a_stopped_strategy_is_sent_again_until_flat(flatten: str) -> None:
    async with w._live(
        guard=True, strategy=_stays_stopped(), before_start=w._protected_long
    ) as live:
        assert live.guard is not None
        await _stopped_after_refused_close(live, flatten)
        # Two ticks before Binance answered: the second sees the first close still alive.
        live.guard._on_tick(None)
        live.guard._on_tick(None)
        assert len(_closes(live)) == 2 and _alive(live) == 1
        await live.drain()
        await _tick(live)
        assert [o.status for o in _closes(live)] == [OrderStatus.REJECTED] * 3
        assert [(str(o.quantity), o.side) for o in _closes(live)][-1] == ("1.000", OrderSide.SELL)
        assert _positions(live) == ["LONG 1.000"]
        w._healthy_venue(live)
        await _tick(live)
        assert _positions(live) == []
        assert [o.status for o in _closes(live)][-1] == OrderStatus.FILLED
        await _tick(live, 3)
        assert len(_closes(live)) == 4


@pytest.mark.parametrize("why", ["hold", "unchecked"])
async def test_no_close_is_sent_while_held_or_unchecked_then_it_goes_on(why: str) -> None:
    async with w._live(
        guard=True, strategy=_stays_stopped(), before_start=w._protected_long
    ) as live:
        await _stopped_after_refused_close(live, "close_all")
        writes = len(live.transport.writes())
        if why == "hold":
            live.held = w.H
        else:
            live.verified = False
        await _tick(live, 3)
        assert len(_closes(live)) == 1 and live.transport.writes()[writes:] == []
        live.held = None
        live.verified = True
        w._healthy_venue(live)
        await _tick(live)
        assert len(_closes(live)) == 2 and _positions(live) == []


async def test_resume_drops_the_pending_close() -> None:
    async with w._live(
        guard=True, strategy=_stays_stopped(), before_start=w._protected_long
    ) as live:
        assert live.guard is not None
        await _stopped_after_refused_close(live, "manual_halt")
        await _tick(live)
        assert len(_closes(live)) == 2
        ok, _text = live.guard.resume()
        assert ok
        # The resumed strategy runs again: the guard's own retry of its close is gone.
        await _tick(live, 3)
        assert len(_closes(live)) == 2 and _positions(live) == ["LONG 1.000"]


async def test_a_close_all_close_ends_once_flat_and_a_later_position_is_left_alone() -> None:
    async with w._live(
        guard=True, strategy=_stays_stopped(), before_start=w._protected_long
    ) as live:
        await _stopped_after_refused_close(live, "close_all")
        w._healthy_venue(live)
        await _tick(live)
        assert _positions(live) == [] and len(_closes(live)) == 2
        await _late_fill(live, OrderSide.BUY, "0.400", "late-after-close-all")
        await _tick(live, 3)
        assert _positions(live) == ["LONG 0.400"] and len(_closes(live)) == 2


async def test_a_stopped_strategy_nobody_asked_to_flatten_is_left_alone() -> None:
    async with w._live(
        guard=True, strategy=_stays_stopped(), before_start=w._protected_long
    ) as live:
        live.strategy.stop()
        await live.drain()
        w._healthy_venue(live)
        await _tick(live, 3)
        assert _closes(live) == [] and _positions(live) == ["LONG 1.000"]


async def test_late_entry_fill_of_a_strategy_the_halt_stopped_is_closed() -> None:
    """Chief ruling R5: HALTED with a stopped strategy is a standing request to be flat."""
    async with w._live(guard=True, strategy=w._compiled()) as live:
        assert live.guard is not None
        assert live.guard.halt(HaltReason.MANUAL, "offline test")
        await live.drain()
        for _ in range(5):
            if live.strategy.is_stopped:
                break
            if live.strategy.is_exiting():
                t = live.kernel.clock.timestamp_ns()
                live.strategy._check_market_exit(TimeEvent("risk-market-exit", UUID4(), t, t))
            await _tick(live)
        assert live.strategy.is_stopped
        await _late_fill(live, OrderSide.BUY, "0.400", "late-after-halt")
        assert _positions(live) == ["LONG 0.400"]
        w._healthy_venue(live)
        await _tick(live, 3)
        assert [(str(o.quantity), o.side, o.status) for o in _closes(live)] == [
            ("0.400", OrderSide.SELL, OrderStatus.FILLED)
        ]
        assert _positions(live) == []


async def test_a_daily_loss_halt_leaves_a_stopped_strategy_alone() -> None:
    """MAX_DAILY_LOSS keeps strategies running: it is no standing flatten request."""
    async with w._live(
        guard=True, strategy=_stays_stopped(), before_start=w._protected_long
    ) as live:
        assert live.guard is not None
        live.strategy.stop()
        await live.drain()
        live.held = w.H  # the halt itself sends nothing
        assert live.guard.halt(HaltReason.MAX_DAILY_LOSS, "offline test")
        live.held = None
        w._healthy_venue(live)
        await _tick(live, 3)
        assert _closes(live) == [] and _positions(live) == ["LONG 1.000"]


# ------------------------------------------------------- R2: closes refused again and again


async def test_three_refused_closes_of_a_stopped_strategy_warn_once_per_position() -> None:
    async with w._live(
        guard=True, strategy=_stays_stopped(), before_start=w._protected_long
    ) as live:
        listener = _listen(live)
        await _stopped_after_refused_close(live, "close_all")
        await _tick(live)
        assert len(_closes(live)) == 2 and _refused(listener) == []
        await _tick(live)
        assert len(_closes(live)) == 3
        sid = str(live.strategy.id)
        long_warning = (
            f"URGENT: {sid}: refused 3 closes of the BTCUSDT-PERP.BINANCE long 1.000 position; "
            "it is still open, closing goes on"
        )
        assert _refused(listener) == [long_warning]
        await _tick(live, 2)
        assert len(_closes(live)) == 5 and _refused(listener) == [long_warning]
        # Flat, then a new (short) position of the stopped strategy: it may warn again.
        w._healthy_venue(live)
        await _tick(live)
        assert _positions(live) == []
        live.transport.request = type(live.transport).request.__get__(live.transport)  # type: ignore[method-assign]
        assert live.guard is not None
        await _late_fill(live, OrderSide.SELL, "0.400", "late-short")
        assert live.guard.halt(HaltReason.MANUAL, "offline test")
        await live.drain()
        await _tick(live, 2)
        short_warning = (
            f"URGENT: {sid}: refused 3 closes of the BTCUSDT-PERP.BINANCE short 0.400 position; "
            "it is still open, closing goes on"
        )
        assert _refused(listener) == [long_warning, short_warning]


async def test_refused_exit_closes_of_a_running_strategy_warn_once() -> None:
    async with w._live(
        guard=True, strategy=_with_exit_attempts(3), before_start=w._protected_long
    ) as live:
        assert live.guard is not None
        listener = _listen(live)
        assert live.guard.halt(HaltReason.MANUAL, "offline test")
        await live.drain()
        counts = []
        for _ in range(10):
            if live.strategy.is_exiting():
                t = live.kernel.clock.timestamp_ns()
                live.strategy._check_market_exit(TimeEvent("risk-market-exit", UUID4(), t, t))
            await _tick(live)
            counts.append(len(_closes(live)))
        assert counts[-1] >= 5, counts  # retries go on past the warning
        sid = str(live.strategy.id)
        assert _refused(listener) == [
            f"URGENT: {sid}: refused 3 closes of the BTCUSDT-PERP.BINANCE long 1.000 position; "
            "it is still open, closing goes on"
        ]
        finished = [m for m in listener.warnings if "market exit finished" in m]
        assert finished == [
            f"URGENT: {sid}: market exit finished with open positions; retrying flatten"
        ]


async def test_the_refused_closes_warning_reaches_telegram_at_the_real_tick(
    seeded: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every refused close sends its own "order rejected" error, so at the guard's 5 s tick the
    60 s error limit is always taken when the warning (sent once) comes. Real node bridge,
    journal and TelegramBot; only the HTTP post and the limiter's clock are the test's."""
    from vibe_quant.paper.node import _GuardBridge

    now = [1_000_000.0]
    monkeypatch.setattr(telegram_mod, "time", SimpleNamespace(time=lambda: now[0]))
    posts: list[str] = []

    async def post(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0)
        posts.append(json.loads(request.content)["text"])
        return httpx.Response(200, json={"ok": True})

    async with w._restarted(seeded, w._protected_long, strategy=_stays_stopped()) as (paper, live):
        assert live.guard is not None
        assert w._agree(paper)
        await w._settle(live, paper)
        live.verified = True
        live.guard._listener = _GuardBridge(paper)
        bot = TelegramBot(TelegramConfig(bot_token="t" * 12, chat_id="1"))
        bot._client = httpx.AsyncClient(transport=httpx.MockTransport(post))
        paper._journal.telegram = bot
        await _stopped_after_refused_close(live, "manual_halt")
        for _ in range(6):
            now[0] += 5  # TradingGuardConfig.check_interval_secs
            await _tick(live)
        await paper._journal.wait_alerts(2.0)

    told = [p for p in posts if "refused 3 closes" in p]
    assert len(told) == 1, posts
    assert "BTCUSDT" in told[0] and "long 1.000" in told[0]


async def test_refused_closes_under_a_hold_do_not_count() -> None:
    """The HOLD alert already says nothing is sent: "closing goes on" would be false."""
    async with w._live(
        guard=True, strategy=_stays_stopped(), before_start=w._protected_long
    ) as live:
        listener = _listen(live)
        await _stopped_after_refused_close(live, "close_all")
        live.held = w.H
        position = live.kernel.cache.positions_open()[0]
        for _ in range(3):
            live.strategy.close_position(position, reduce_only=True)
            await live.drain()
        assert [o.status for o in _closes(live)[1:]] == [OrderStatus.DENIED] * 3
        assert _refused(listener) == []


async def test_the_guard_leaves_the_close_to_a_strategy_that_still_exits() -> None:
    """A running strategy retries its own refused close; the guard tick must not add one."""
    async with w._live(guard=True, strategy=w._compiled(), before_start=w._protected_long) as live:
        assert live.guard is not None
        assert live.guard.halt(HaltReason.MANUAL, "offline test")
        await live.drain()
        assert live.strategy.is_exiting()
        assert _alive(live) == 0
        before = len(_closes(live))
        live.guard._on_tick(None)  # no drain: NT's own exit timer would run meanwhile
        assert len(_closes(live)) == before


async def test_a_resting_entry_of_a_stopped_strategy_is_cancelled_again() -> None:
    """The cancel sent at the halt was refused: while the entry rests it can still fill, so the
    guard tick cancels it again until Binance confirms, and leaves the protection alone."""
    async with w._live(
        guard=True, strategy=_stays_stopped(), before_start=w._protected_long
    ) as live:
        entry = live.accepted(
            live.strategy.order_factory.limit(
                live.iid, OrderSide.BUY, Quantity.from_str("0.400"), price=Price.from_str("9900.0")
            )
        )
        await _stopped_after_refused_close(live, "manual_halt")
        assert entry.status == OrderStatus.ACCEPTED  # Binance refused the first cancel
        w._accept_cancels(live)
        await _tick(live)
        assert entry.status == OrderStatus.CANCELED
        assert w._protection(live) == [("LIMIT", "ACCEPTED"), ("STOP_MARKET", "ACCEPTED")]


@pytest.mark.parametrize("flatten", ["manual_halt", "close_all"])
async def test_an_entry_binance_never_cancels_warns_once_and_its_late_fill_is_closed(
    flatten: str,
) -> None:
    """Three more cancels, one URGENT warning, then silence. The flatten stays owed while the
    entry can still fill, also when the position itself is already closed."""
    async with w._live(
        guard=True, strategy=_stays_stopped(), before_start=w._protected_long
    ) as live:
        listener = _listen(live)
        entry = live.accepted(
            live.strategy.order_factory.limit(
                live.iid, OrderSide.BUY, Quantity.from_str("0.400"), price=Price.from_str("9900.0")
            )
        )
        await _stopped_after_refused_close(live, flatten)
        w._healthy_venue(live)  # takes the close, still refuses every cancel

        def refused_cancels() -> int:
            return sum(isinstance(e, OrderCancelRejected) for e in entry.events)

        assert refused_cancels() == 1  # the flatten's own cancel
        await _tick(live, 3)
        assert _positions(live) == [] and refused_cancels() == 4
        assert not any("entry order" in m for m in listener.warnings)
        await _tick(live, 5)
        assert refused_cancels() == 4 and entry.status == OrderStatus.ACCEPTED
        assert [m for m in listener.warnings if "entry order" in m] == [
            f"URGENT: {live.strategy.id}: entry order {entry.client_order_id} still rests on "
            "BTCUSDT-PERP.BINANCE after 3 cancels; cancel it on Binance (if it fills, the bot "
            "closes the position)"
        ]
        _fill(live, entry, "0.400", "late-entry")
        await live.drain()
        assert _positions(live) == ["LONG 0.400"]
        await _tick(live)
        assert _positions(live) == []


# ------------------------------------------- R3: an old reduce-only order blocks the entry


def _resting(
    live: w._Live, kind: str, strategy_id: StrategyId | None = None, iid: Any = None
) -> Any:
    factory = live.strategy.order_factory
    instrument_id = iid or live.iid
    qty = Quantity.from_str("1.000")
    if strategy_id is not None:
        order = TestExecStubs.limit_order(
            instrument=live.kernel.cache.instrument(instrument_id),
            order_side=OrderSide.SELL,
            price=Price.from_str("11000.0"),
            quantity=qty,
            trader_id=live.strategy.trader_id,
            strategy_id=strategy_id,
        )
        order = type(order)(
            trader_id=order.trader_id,
            strategy_id=order.strategy_id,
            instrument_id=order.instrument_id,
            client_order_id=order.client_order_id,
            order_side=order.side,
            quantity=order.quantity,
            price=order.price,
            init_id=UUID4(),
            ts_init=0,
            reduce_only=True,
        )
    elif kind == "stop":
        order = factory.stop_market(
            instrument_id,
            OrderSide.SELL,
            qty,
            trigger_price=Price.from_str("9000.0"),
            reduce_only=True,
        )
    else:
        order = factory.limit(
            instrument_id, OrderSide.SELL, qty, price=Price.from_str("11000.0"), reduce_only=True
        )
    return live.accepted(order)


def _entry_reason(live: w._Live) -> str | None:
    assert live.guard is not None
    entry = live.strategy.order_factory.limit(
        live.iid, OrderSide.BUY, Quantity.from_str("0.400"), price=Price.from_str("10000.0")
    )
    return live.guard._checked_denial_reason(entry)


@pytest.mark.parametrize(
    ("kind", "cancel_age_secs", "warns"),
    [
        ("stop", None, True),
        ("take_profit", None, True),
        ("stop", 59, False),
        ("take_profit", 59, False),
        ("stop", 61, True),
        ("take_profit", 61, True),
    ],
)
async def test_entry_waits_while_an_own_reduce_only_order_is_on_the_coin(
    kind: str, cancel_age_secs: int | None, warns: bool
) -> None:
    """R3/R3c/R3d: the entry is denied while the old leg is open. A leg whose cancel is not
    waiting for an answer (refused or never sent: ACCEPTED), or has waited over 60 s, warns
    once per order id; one waiting for a recent cancel answer (PENDING_CANCEL) denies
    silently. (The node's live clock moves on, so the edges are checked at 59 s / 61 s.)"""
    async with w._live(guard=True, strategy=Strategy(StrategyConfig(order_id_tag="000"))) as live:
        listener = _listen(live)
        # What the entry meets without any leftover (this harness has no verified leverage).
        baseline = _entry_reason(live)
        assert baseline == "VQ_GUARD: margin limit: leverage unverified for BTCUSDT-PERP.BINANCE"
        leftover = _resting(live, kind)
        if cancel_age_secs is not None:
            sent = live.kernel.clock.timestamp_ns() - cancel_age_secs * 1_000_000_000
            leftover.apply(
                OrderPendingCancel(
                    trader_id=leftover.trader_id,
                    strategy_id=leftover.strategy_id,
                    instrument_id=leftover.instrument_id,
                    client_order_id=leftover.client_order_id,
                    venue_order_id=leftover.venue_order_id,
                    account_id=leftover.account_id,
                    event_id=UUID4(),
                    ts_event=sent,
                    ts_init=sent,
                )
            )
            live.kernel.cache.update_order(leftover)
            assert leftover.status == OrderStatus.PENDING_CANCEL
        denial = (
            f"{GATE_DENIAL_PREFIX}: reduce-only order {leftover.client_order_id} for "
            "BTCUSDT-PERP.BINANCE still open; no entry until it is closed"
        )
        assert [_entry_reason(live), _entry_reason(live)] == [denial, denial]
        cid = leftover.client_order_id
        warning = (
            f"URGENT: BTCUSDT-PERP.BINANCE reduce-only order {cid}: new trades on "
            "BTCUSDT-PERP.BINANCE are blocked until this old order is gone; cancel it on "
            "Binance, or restart the bot if Binance does not show it"
        )
        assert listener.warnings == ([warning] if warns else [])
        live.kernel.exec_engine.process(
            TestEventStubs.order_canceled(leftover, account_id=w._ACCOUNT)
        )
        await live.drain()
        assert leftover.is_closed
        assert _entry_reason(live) == baseline


@pytest.mark.parametrize("where", ["other_strategy", "other_coin"])
async def test_a_reduce_only_order_of_another_strategy_or_coin_does_not_block(where: str) -> None:
    async with w._live(guard=True, strategy=Strategy(StrategyConfig(order_id_tag="000"))) as live:
        baseline = _entry_reason(live)
        if where == "other_strategy":
            _resting(live, "take_profit", strategy_id=StrategyId("Other-001"))
        else:
            eth = create_instrument("ETHUSDT")
            live.kernel.cache.add_instrument(eth)
            _resting(live, "take_profit", iid=eth.id)
        assert _entry_reason(live) == baseline


@pytest.mark.parametrize("legs", ["own_bracket", "older_bracket"])
async def test_bracket_legs_block_only_a_later_entry(legs: str) -> None:
    """The entry's own bracket SL/TP (same order list, in the cache before the gate sees the
    list) never block it; the legs of an older bracket still on the coin do."""
    async with w._live(guard=True, strategy=Strategy(StrategyConfig(order_id_tag="000"))) as live:
        assert live.guard is not None
        baseline = _entry_reason(live)

        def bracket() -> Any:
            return live.strategy.order_factory.bracket(
                live.iid,
                OrderSide.BUY,
                Quantity.from_str("0.400"),
                entry_order_type=OrderType.LIMIT,
                entry_price=Price.from_str("10000.0"),
                sl_trigger_price=Price.from_str("9000.0"),
                tp_price=Price.from_str("11000.0"),
            )

        older = bracket()
        if legs == "older_bracket":
            for leg in older.orders[1:]:
                live.accepted(leg)
            entry = bracket().first
        else:
            for leg in older.orders:
                live.kernel.cache.add_order(leg)
            entry = older.first
        reason = live.guard._checked_denial_reason(entry)
        if legs == "own_bracket":
            assert reason == baseline
        else:
            assert reason == (
                f"{GATE_DENIAL_PREFIX}: reduce-only order {older.orders[1].client_order_id} for "
                "BTCUSDT-PERP.BINANCE still open; no entry until it is closed"
            )
