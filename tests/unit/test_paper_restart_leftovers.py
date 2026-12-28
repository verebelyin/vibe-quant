"""After a restart: the bot's own stop or target left on a flat coin is confirmed gone or
the user is told; an entry that filled while the bot was off is protected (bead
vibe-quant-wmltk, rows N1-N7).

Harness: ``tests/unit/test_paper_wire_gate.py``'s ``owned_restart`` (REAL restore path,
REAL node predicates over the REAL Binance exec client and a recording transport that
refuses every write unless a test answers it); the first agreeing venue check runs the
node's SL/TP re-check. No network.
"""

from __future__ import annotations

import asyncio
import contextlib
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import pytest
from nautilus_trader.model.enums import OrderSide, OrderStatus
from nautilus_trader.model.identifiers import ClientOrderId
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.test_kit.stubs.events import TestEventStubs

from tests.unit.test_audit_paper_node import seeded as seeded  # noqa: F401  # fixture
from tests.unit.test_paper_protection import (
    _HAND_TP,
    _OWN_ORPHAN,
    _compiled,
    _deleted_ids,
    _resting_on_flat_coin,
)
from tests.unit.test_paper_wire_gate import (
    _ACCOUNT,
    _accept_cancels,
    _healthy_venue,
    _Live,
    _protection,
    _settle,
    first_check,
    owned_restart,
)
from tests.unit.test_paper_wire_gate import (  # autouse: requests reach the fake transport
    _real_send_to_fake_transport as _real_send_to_fake_transport,  # noqa: F401
)
from vibe_quant.paper.protection import FLAT, RepairMemo, repair

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from vibe_quant.paper.node import PaperTradingNode

_STOP_CANCEL = ("DELETE", "/fapi/v1/algoOrder")
_OWN_ENTRY = "O-20261121-000000-007-000-92"
_BLOCKED = "stay blocked until it is cancelled on Binance"


@contextlib.asynccontextmanager
async def _restart(
    seeded: dict[str, Any],  # noqa: F811
    cid: str = _OWN_ORPHAN,
    kind: str = "stop",
    own: bool = True,
) -> AsyncIterator[tuple[PaperTradingNode, _Live, list[str]]]:
    """A restart on a flat BTC coin (record, NT and Binance) with ``cid`` (``kind``
    stop|tp) resting: the bot's own from before (``own``) or a hand order. Yields the
    node, the harness and every alert message the node sends."""
    prior = {
        "state": "running",
        "owned_net": {"BTCUSDT": "0"},
        "own_orders": {cid: "0"} if own else {},
    }
    async with owned_restart(
        seeded, prior, _resting_on_flat_coin(cid, kind), strategy=_compiled(claims=True)
    ) as (paper, live):
        alerts: list[str] = []
        paper._journal.alert = lambda alert: alerts.append(alert.message)  # type: ignore[method-assign]
        yield paper, live, alerts


def _hold_deletes(live: _Live) -> tuple[asyncio.Event, asyncio.Event]:
    """Every DELETE waits at the transport until ``release`` is set (Binance silent);
    ``reached`` is set once one arrived."""
    request = live.transport.request
    reached, release = asyncio.Event(), asyncio.Event()

    async def delay(method: Any, url: str, **kwargs: Any) -> Any:
        if str(method).endswith("DELETE"):
            reached.set()
            await release.wait()
        return await request(method, url, **kwargs)

    live.transport.request = delay  # type: ignore[method-assign,assignment]
    return reached, release


def _accept_from(live: _Live, n: int) -> None:
    """Binance refuses the first ``n - 1`` DELETEs and accepts the ``n``-th on."""
    refuse = live.transport.request
    _accept_cancels(live)
    accept = live.transport.request
    seen = 0

    async def request(method: Any, url: str, **kwargs: Any) -> Any:
        nonlocal seen
        if str(method).endswith("DELETE"):
            seen += 1
            if seen < n:
                return await refuse(method, url, **kwargs)
        return await accept(method, url, **kwargs)

    live.transport.request = request  # type: ignore[method-assign,assignment]


def _level(order: Any) -> Any:
    return order.trigger_price if order.has_trigger_price else order.price


def _status(live: _Live, cid: str) -> OrderStatus:
    order = live.kernel.cache.order(ClientOrderId(cid))
    assert order is not None
    return order.status


async def test_unanswered_leftover_cancel_keeps_the_strategy_waiting(
    seeded: dict[str, Any],  # noqa: F811
) -> None:
    """N1: the own leftover stop's cancel is sent and Binance has not answered: the
    re-check keeps waiting (polls every second) and sends nothing else."""
    async with _restart(seeded) as (paper, live, alerts):
        ids = _deleted_ids(live)
        reached, release = _hold_deletes(live)
        try:
            agreed = await first_check(paper, live, "0")
            await live.drain()
            await asyncio.sleep(1.2)  # one poll of the re-check
            await live.drain()
            sent = reached.is_set()
            waiting = [str(s.id) for s in paper._rearm_waiting]
            status = _status(live, _OWN_ORPHAN)
            writes = live.transport.writes()
            deleted, told = list(ids), list(alerts)
        finally:
            release.set()
            await live.drain()

    assert (agreed, sent) == (True, True)
    assert waiting == [str(live.strategy.id)]
    assert status == OrderStatus.PENDING_CANCEL
    assert writes == []  # the one DELETE is still at the transport, nothing else came
    assert deleted == []
    assert told == []


async def test_confirmed_leftover_cancel_ends_the_wait_without_an_alert(
    seeded: dict[str, Any],  # noqa: F811
) -> None:
    """N2: Binance confirms the cancel: the stop is gone, the re-check ends, no alert."""
    async with _restart(seeded) as (paper, live, alerts):
        _accept_cancels(live)
        agreed = await first_check(paper, live, "0")
        await _settle(live, paper)
        status = _status(live, _OWN_ORPHAN)
        writes = live.transport.writes()
        waiting = list(paper._rearm_waiting)

    assert agreed is True
    assert status == OrderStatus.CANCELED
    assert writes == [_STOP_CANCEL]
    assert waiting == []
    assert alerts == []


@pytest.mark.parametrize("accepted", [2, 3])
async def test_refused_leftover_cancel_is_sent_again(
    seeded: dict[str, Any],  # noqa: F811
    accepted: int,
) -> None:
    """N3: Binance refuses the cancel, the order still rests: a later pass cancels it
    again; Binance confirms the ``accepted``-th (the third is the last one sent): gone,
    no alert."""
    async with _restart(seeded) as (paper, live, alerts):
        _accept_from(live, accepted)
        ids = _deleted_ids(live)
        agreed = await first_check(paper, live, "0")
        await _settle(live, paper)
        status = _status(live, _OWN_ORPHAN)
        waiting = list(paper._rearm_waiting)

    assert agreed is True
    assert ids == [_OWN_ORPHAN] * accepted
    assert status == OrderStatus.CANCELED
    assert waiting == []
    assert alerts == []


async def test_three_refused_cancels_alert_once_and_stop(
    seeded: dict[str, Any],  # noqa: F811
) -> None:
    """N4: Binance refuses all three cancels of the bot's old take-profit: ONE critical
    alert names the coin and the order and says new trades stay blocked; no fourth cancel,
    no endless poll, and a later re-check (after a hold clears) neither cancels nor
    alerts again."""
    async with _restart(seeded, kind="tp") as (paper, live, alerts):
        ids = _deleted_ids(live)
        agreed = await first_check(paper, live, "0")
        await _settle(live, paper)
        first = (list(ids), list(alerts), list(paper._rearm_waiting), paper._rearm_timer)
        paper._protect_adopted_positions()  # the re-check a cleared hold starts again
        await _settle(live, paper)
        status = _status(live, _OWN_ORPHAN)

    assert agreed is True
    cancels, sent_alerts, waiting, timer = first
    assert cancels == [_OWN_ORPHAN] * 3
    assert (waiting, timer) == ([], None)
    assert sent_alerts == [
        "paper PAPER-007: BTCUSDT: the bot's old take-profit O-20261121-000000-007-000-91 "
        "still rests on Binance on a flat coin (3 cancels refused); new trades on "
        "BTCUSDT stay blocked until it is cancelled on Binance (not shown there: restart)"
    ]
    assert ids == [_OWN_ORPHAN] * 3  # nothing more after the second re-check
    assert alerts == sent_alerts
    assert status == OrderStatus.ACCEPTED


async def test_three_refused_stop_cancels_name_the_stop(
    seeded: dict[str, Any],  # noqa: F811
) -> None:
    """N4 for the stop leg, a second order id: the alert names THAT order and leg."""
    other = "O-20261121-000000-007-000-95"
    async with _restart(seeded, cid=other) as (paper, live, alerts):
        ids = _deleted_ids(live)
        await first_check(paper, live, "0")
        await _settle(live, paper)
        writes = live.transport.writes()

    assert ids == [other] * 3
    assert writes == [_STOP_CANCEL] * 3
    [alert] = alerts
    assert other in alert and "stop" in alert and _BLOCKED in alert
    assert "take-profit" not in alert


async def test_position_opening_during_the_wait_gets_its_normal_repair(
    seeded: dict[str, Any],  # noqa: F811
) -> None:
    """N5: while the leftover stop's cancel waits, an own entry fills (long 0.400) and the
    strategy places its stop and take-profit. When Binance refuses the cancel, the next
    pass is the position's normal repair (every leg rests: nothing to send, the check
    ends); the leftover is not cancelled again and no leftover alert is sent."""
    async with _restart(seeded) as (paper, live, alerts):
        _healthy_venue(live, fill=False)
        ids = _deleted_ids(live)
        reached, release = _hold_deletes(live)
        try:
            await first_check(paper, live, "0")
            await live.drain()
            assert reached.is_set()
            paper._ownership.admit(_OWN_ENTRY)
            entry = live.accepted(
                live.strategy.order_factory.market(
                    live.iid,
                    OrderSide.BUY,
                    Quantity.from_str("0.400"),
                    client_order_id=ClientOrderId(_OWN_ENTRY),
                )
            )
            live.kernel.exec_engine.process(
                TestEventStubs.order_filled(
                    entry,
                    instrument=live.kernel.cache.instrument(live.iid),
                    account_id=_ACCOUNT,
                    last_px=Price.from_str("10000.0"),
                )
            )
            await live.drain()
        finally:
            release.set()
        await _settle(live, paper)
        writes = live.transport.writes()
        legs = _protection(live)
        owned = paper._ownership.owned("BTCUSDT")
        waiting = list(paper._rearm_waiting)
        leftover = _status(live, _OWN_ORPHAN)

    assert owned == Decimal("0.400")
    assert ids == [_OWN_ORPHAN]
    # the strategy's own legs for its entry, then the held DELETE reaches the transport
    assert writes == [("POST", "/fapi/v1/algoOrder"), ("POST", "/fapi/v1/order"), _STOP_CANCEL]
    assert legs == [("LIMIT", "ACCEPTED"), ("STOP_MARKET", "ACCEPTED"), ("STOP_MARKET", "ACCEPTED")]
    assert leftover == OrderStatus.ACCEPTED  # it covers the position now: not cancelled again
    assert waiting == []
    assert not any(_BLOCKED in a for a in alerts)


async def test_hand_order_on_the_flat_coin_is_never_cancelled_or_waited_for(
    seeded: dict[str, Any],  # noqa: F811
) -> None:
    """N6: a hand reduce-only take-profit on the flat coin: the check holds on it, nothing
    is cancelled and the re-check never waits for it (is_own rule unchanged)."""
    async with _restart(seeded, cid=_HAND_TP, kind="tp", own=False) as (paper, live, alerts):
        ids = _deleted_ids(live)
        agreed = await first_check(paper, live, "0")
        await _settle(live, paper)
        waiting = list(paper._rearm_waiting)
        status = _status(live, _HAND_TP)

    assert agreed is False
    assert ids == []
    assert waiting == []
    assert status == OrderStatus.ACCEPTED
    assert not any(_BLOCKED in a for a in alerts)


async def test_hand_order_being_cancelled_is_not_waited_for(
    seeded: dict[str, Any],  # noqa: F811
) -> None:
    """N6 at the repair: a hand take-profit some other path is cancelling (PENDING_CANCEL)
    on a coin flat everywhere is not the bot's to wait for: the pass is final (FLAT),
    nothing sent."""
    async with _restart(seeded, cid=_HAND_TP, kind="tp", own=False) as (_paper, live, _alerts):
        order = live.kernel.cache.order(ClientOrderId(_HAND_TP))
        order.apply(TestEventStubs.order_pending_cancel(order))
        live.kernel.cache.update_order(order)
        report = repair(
            live.strategy,
            owned=Decimal(0),
            memo=RepairMemo(),
            is_own=lambda _cid: False,
            venue_flat=True,
        )
        await live.drain()
        writes = live.transport.writes()

    assert (report.state, report.sent) == (FLAT, ())
    assert writes == []


async def _entry_filled_while_off(live: _Live) -> None:
    """The bot's own market entry (in the saved ``own_orders``, unfilled at shutdown)
    filled BUY 0.400 @ 10000 while the bot was off: NT reconciles the fill and the long
    before any actor listens."""
    entry = live.accepted(
        live.strategy.order_factory.market(
            live.iid,
            OrderSide.BUY,
            Quantity.from_str("0.400"),
            client_order_id=ClientOrderId(_OWN_ENTRY),
        )
    )
    live.kernel.exec_engine.process(
        TestEventStubs.order_filled(
            entry,
            instrument=live.kernel.cache.instrument(live.iid),
            account_id=_ACCOUNT,
            last_px=Price.from_str("10000.0"),
        )
    )


async def test_entry_filled_while_the_bot_was_off_is_protected_at_the_next_start(
    seeded: dict[str, Any],  # noqa: F811
) -> None:
    """N7: an own entry open at shutdown filled on Binance while the bot was off. The
    next start counts it as the bot's own (record 0 -> 0.400) and the first agreeing
    check repairs it: stop and take-profit sent at the strategy's 5 % levels."""
    prior = {"state": "running", "owned_net": {"BTCUSDT": "0"}, "own_orders": {_OWN_ENTRY: "0"}}
    async with owned_restart(
        seeded, prior, _entry_filled_while_off, strategy=_compiled(claims=True)
    ) as (paper, live):
        alerts: list[str] = []
        paper._journal.alert = lambda alert: alerts.append(alert.message)  # type: ignore[method-assign]
        _healthy_venue(live, fill=False)
        agreed = await first_check(paper, live, "0.400")
        await _settle(live, paper)
        owned = paper._ownership.owned("BTCUSDT")
        writes = live.transport.writes()
        legs = sorted(
            (o.order_type.name, str(o.quantity), str(_level(o)), o.status.name)
            for o in live.kernel.cache.orders()
            if o.is_reduce_only and o.status != OrderStatus.REJECTED  # start-up legs: gated
        )

    assert agreed is True
    assert owned == Decimal("0.400")
    assert sorted(writes) == [("POST", "/fapi/v1/algoOrder"), ("POST", "/fapi/v1/order")]
    assert legs == [
        ("LIMIT", "0.400", "10500.0", "ACCEPTED"),
        ("STOP_MARKET", "0.400", "9500.0", "ACCEPTED"),
    ]
    assert alerts == []
