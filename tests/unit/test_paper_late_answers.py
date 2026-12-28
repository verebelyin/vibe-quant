"""Which protective leg survives when Binance answers late, out of order or not at all.

A real NautilusTrader node with the real Binance adapter talks to an in-process venue that
answers each write only when the test releases it (accepted or refused), so answers arrive in
any order, also after the position closed and the next one opened. Offline.

The rule, checked on every cancel of a stop while a position is open: another stop that rests
on the venue covers at least as much of the open quantity. Then a wire hold after any write
cannot leave the position with less protection than it had.
"""

from __future__ import annotations

import asyncio
import json
import random
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
from nautilus_trader.model.enums import OrderSide, OrderStatus, OrderType
from nautilus_trader.model.identifiers import ClientOrderId, TradeId, VenueOrderId
from nautilus_trader.model.objects import Price, Quantity
from nautilus_trader.test_kit.stubs.events import TestEventStubs

from tests.unit import test_paper_wire_gate as wire
from tests.unit.test_paper_wire_gate import _real_send_to_fake_transport  # noqa: F401
from vibe_quant.paper.protection import RepairMemo, repair

RESTING = (OrderStatus.ACCEPTED, OrderStatus.PARTIALLY_FILLED)
UNANSWERED = (OrderStatus.INITIALIZED, OrderStatus.SUBMITTED, OrderStatus.PENDING_UPDATE)
#: Random runs of one position; raise it for a longer local search (0.6 s CPU each).
SEEDS = 6
#: Runs that also close and reopen; these seeds broke earlier versions of the rule.
REOPEN_SEEDS = (11, 16, 17, 25, 32, 38, 53, 112)


class Venue:
    """Answers a write when released; keeps its own book of resting legs."""

    def __init__(self, live: Any) -> None:
        self.live = live
        self.auto = True
        self.pending: list[dict[str, Any]] = []
        self.book: dict[str, Any] = {}
        self.deleting: set[str] = set()
        self.ids = 500
        self.trace: list[str] = []
        self.peak = {OrderType.STOP_MARKET: 0, OrderType.LIMIT: 0}
        self.fake = live.transport.request
        live.transport.request = self.request

    def legs(self, kind: Any) -> list[Any]:
        return [o for o in self.book.values() if o.order_type == kind]

    async def request(self, method: Any, url: str, **kw: Any) -> Any:
        verb = str(method).rsplit(".", 1)[-1]
        if verb == "GET":
            return await self.fake(method, url, **kw)
        parts = urlparse(url)
        q = parse_qs(parts.query)
        cid = (
            q.get("newClientOrderId") or q.get("clientAlgoId") or q.get("origClientOrderId") or [""]
        )[0]
        order = self.live.kernel.cache.order(ClientOrderId(cid)) if cid else None
        req = {
            "verb": verb,
            "path": parts.path,
            "cid": cid,
            "order": order,
            "ev": asyncio.Event(),
            "ok": True,
        }
        self.live.transport.calls.append((verb, parts.path))
        self.trace.append(
            f"wire {verb} {cid[-3:]} {order.order_type.name if order else '?'} {order.quantity if order else ''}"
        )
        if verb == "DELETE":
            self.deleting.add(cid)
        else:
            unfinished = [
                o
                for o in self.live.kernel.cache.orders()
                if order is not None
                and o.order_type == order.order_type
                and o.is_reduce_only
                and not o.is_closed
            ]
            if order is not None and order.order_type in self.peak:
                self.peak[order.order_type] = max(self.peak[order.order_type], len(unfinished))
        if not self.auto:
            self.pending.append(req)
            await req["ev"].wait()
        return self._answer(req)

    def _answer(self, req: dict[str, Any]) -> Any:
        order, cid, kernel = req["order"], req["cid"], self.live.kernel
        algo = req["path"].endswith("/algoOrder")
        if req["verb"] == "DELETE":
            self.deleting.discard(cid)
            if req["ok"] and cid in self.book:
                del self.book[cid]
                kernel.exec_engine.process(
                    TestEventStubs.order_canceled(order, account_id=wire._ACCOUNT)
                )
                self.trace.append(f"venue canceled {cid[-3:]}")
                if algo:
                    body: dict[str, Any] = {
                        "algoId": 900,
                        "clientAlgoId": cid,
                        "code": "200",
                        "msg": "success",
                    }
                else:
                    body = {
                        "orderId": 1,
                        "clientOrderId": cid,
                        "symbol": "BTCUSDT",
                        "side": "SELL",
                        "positionSide": "BOTH",
                        "timeInForce": "GTC",
                        "reduceOnly": True,
                        "price": str(order.price) if order.has_price else "0",
                        "origQty": str(order.quantity),
                        "executedQty": "0",
                        "status": "CANCELED",
                        "type": order.order_type.name,
                    }
                return SimpleNamespace(status=200, body=json.dumps(body).encode(), headers={})
            self.trace.append(f"venue refused DELETE {cid[-3:]}")
            return SimpleNamespace(
                status=400,
                body=json.dumps({"code": -2011, "msg": "Unknown order sent."}).encode(),
                headers={},
            )
        if (
            req["ok"]
            and order is not None
            and order.is_reduce_only
            and order.order_type != OrderType.MARKET
        ):
            self.ids += 1
            vid = VenueOrderId(str(self.ids))
            self.book[cid] = order
            kernel.exec_engine.process(
                TestEventStubs.order_accepted(order, account_id=wire._ACCOUNT, venue_order_id=vid)
            )
            self.trace.append(f"venue accepted {cid[-3:]} {order.order_type.name} {order.quantity}")
            body = {
                "symbol": "BTCUSDT",
                "side": order.side.name,
                "positionSide": "BOTH",
                "timeInForce": "GTC",
                "reduceOnly": True,
            }
            if algo:
                body |= {
                    "algoId": self.ids,
                    "clientAlgoId": cid,
                    "algoType": "CONDITIONAL",
                    "orderType": "STOP_MARKET",
                    "quantity": str(order.quantity),
                    "algoStatus": "NEW",
                    "triggerPrice": str(order.trigger_price),
                    "price": "0",
                    "icebergQuantity": None,
                    "selfTradePreventionMode": "NONE",
                    "workingType": "CONTRACT_PRICE",
                    "priceMatch": "NONE",
                    "closePosition": False,
                    "priceProtect": False,
                    "createTime": 0,
                    "updateTime": 0,
                    "triggerTime": 0,
                    "goodTillDate": 0,
                }
            else:
                body |= {
                    "orderId": self.ids,
                    "clientOrderId": cid,
                    "price": str(order.price) if order.has_price else "0",
                    "origQty": str(order.quantity),
                    "executedQty": "0",
                    "status": "NEW",
                    "type": order.order_type.name,
                }
            return SimpleNamespace(status=200, body=json.dumps(body).encode(), headers={})
        self.trace.append(f"venue refused POST {cid[-3:]}")
        return SimpleNamespace(
            status=400,
            body=json.dumps({"code": -2010, "msg": "test venue reject"}).encode(),
            headers={},
        )

    def release(self, req: dict[str, Any], ok: bool) -> None:
        req["ok"] = ok
        self.pending.remove(req)
        req["ev"].set()


def _pos(live: Any) -> Any:
    for p in live.kernel.cache.positions_open():
        return p
    return None


async def quick(live: Any, rounds: int = 1) -> None:
    """A short drain of NT's live queues."""
    for _ in range(rounds):
        tasks = [
            asyncio.create_task(queue())
            for engine in (live.kernel.risk_engine, live.kernel.exec_engine)
            for queue in (engine._run_cmd_queue, engine._run_evt_queue)
        ]
        for _ in range(40):
            await asyncio.sleep(0)
        await asyncio.sleep(0.004)
        for _ in range(20):
            await asyncio.sleep(0)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def market(
    live: Any,
    side: str,
    qty: str,
    *,
    reduce_only: bool,
    opens: bool,
    n: int,
    px: str = "10000.0",
) -> None:
    """A market order of ours that Binance accepted (the strategy gets the event) and filled."""
    k = live.kernel
    order = live.strategy.order_factory.market(
        live.iid, OrderSide[side], Quantity.from_str(qty), reduce_only=reduce_only
    )
    live.orders += 1
    k.cache.add_order(order)
    order.apply(TestEventStubs.order_submitted(order, account_id=wire._ACCOUNT))
    k.cache.update_order(order)
    vid = VenueOrderId(str(live.orders))
    k.exec_engine.process(
        TestEventStubs.order_accepted(order, account_id=wire._ACCOUNT, venue_order_id=vid)
    )
    p = _pos(live)
    k.exec_engine.process(
        TestEventStubs.order_filled(
            order,
            instrument=k.cache.instrument(live.iid),
            account_id=wire._ACCOUNT,
            venue_order_id=vid,
            trade_id=TradeId(f"t{n}"),
            position_id=None if opens or p is None else p.id,
            last_qty=Quantity.from_str(qty),
            last_px=Price.from_str(px),
        )
    )


def watch_cancels(live: Any, venue: Venue, out: list[str]) -> None:
    """DECISION invariant at every ``strategy.cancel_order`` (template and repair both use it)."""
    real = live.strategy.cancel_order

    def checked(order: Any, *a: Any, **kw: Any) -> None:
        pos = _pos(live)
        if pos is not None and order.is_reduce_only and order.order_type == OrderType.STOP_MARKET:
            q = pos.quantity
            cid = str(order.client_order_id)
            others = [
                o
                for c, o in venue.book.items()
                if c != cid
                and c not in venue.deleting
                and o.order_type == OrderType.STOP_MARKET
                and o.status in RESTING
                and o.side == order.side
            ]
            best = max((min(o.leaves_qty, q) for o in others), default=0)
            line = f"cancel stop {order.quantity} ({order.status.name}) pos {q}: best other resting {best}"
            if cid in venue.book and best < min(order.leaves_qty, q):
                out.append(line)
        venue.trace.append(
            f"decide cancel {str(order.client_order_id)[-3:]} {order.order_type.name} {order.quantity}"
        )
        real(order, *a, **kw)

    live.strategy.cancel_order = checked


def unsettled(live: Any) -> bool:
    """node._protection_unsettled: the node's repair waits while this is true."""
    for o in live.kernel.cache.orders(instrument_id=live.iid):
        if o.status in UNANSWERED or (o.order_type == OrderType.MARKET and o.is_open):
            return True
    return False


@pytest.mark.parametrize(
    ("reopen", "seed"),
    [(False, s) for s in range(SEEDS)] + [(True, s) for s in REOPEN_SEEDS],
)
async def test_no_cancel_reduces_stop_coverage(reopen: bool, seed: int) -> None:
    rng = random.Random(seed)
    refuse = 0.15 if seed % 2 else 0.0  # even seeds: no refusal, convergence is asserted
    hold_at = rng.randrange(4, 40) if seed % 3 == 0 else None
    async with wire._live(strategy=wire._compiled()) as live:
        venue = Venue(live)
        hard: list[str] = []
        watch_cancels(live, venue, hard)
        market(live, "BUY", "1.000", reduce_only=False, opens=True, n=0)
        await quick(live, 3)
        assert [str(o.quantity) for o in venue.legs(OrderType.STOP_MARKET)] == ["1.000"], (
            venue.trace
        )
        venue.auto = False
        memo = RepairMemo()
        refusals = 0
        trigger = 9000
        can_trail = hasattr(live.strategy, "_replace_protective")
        for step in range(1, 46):
            pos = _pos(live)
            acts = ["answer"] * 5 if venue.pending else []
            if pos is not None:
                q = Decimal(str(pos.quantity))
                if q > Decimal("0.2"):
                    acts += ["shrink"] * 2
                if q < Decimal("2.5"):
                    acts += ["grow"] * 2
                if can_trail:
                    acts += ["trail"]
                acts += ["repair"]
                if any(
                    o.leaves_qty > Quantity.from_str("0.100") for o in venue.legs(OrderType.LIMIT)
                ) and q > Decimal("0.2"):
                    acts += ["tpfill"]
                if reopen:
                    acts += ["close"]
            elif reopen:
                acts += ["open"] * 3
            if not acts:
                break
            act = rng.choice(acts)
            if hold_at == step:
                live.held = wire.H
                venue.trace.append("HOLD latched")
            if act == "answer":
                req = rng.choice(venue.pending)
                ok = rng.random() >= refuse
                refusals += not ok
                venue.release(req, ok)
            elif act == "shrink":
                room = int((q - Decimal("0.1")) * 10)
                amount = Decimal(rng.randint(1, max(1, room))) / 10
                venue.trace.append(f"fill close {amount}")
                market(live, "SELL", f"{amount:.3f}", reduce_only=True, opens=False, n=step)
            elif act == "grow":
                amount = Decimal(rng.randint(1, 6)) / 10
                venue.trace.append(f"fill entry {amount}")
                market(live, "BUY", f"{amount:.3f}", reduce_only=False, opens=False, n=step)
            elif act == "close":
                venue.trace.append(f"fill close ALL {q}")
                market(live, "SELL", str(pos.quantity), reduce_only=True, opens=False, n=step)
            elif act == "open":
                venue.trace.append("fill entry opens 1.000")
                market(live, "BUY", "1.000", reduce_only=False, opens=True, n=step)
            elif act == "tpfill":
                tp = rng.choice(
                    [
                        o
                        for o in venue.legs(OrderType.LIMIT)
                        if o.leaves_qty > Quantity.from_str("0.100")
                    ]
                )
                room = min(int(Decimal(str(tp.leaves_qty)) * 10), int((q - Decimal("0.1")) * 10))
                amount = Decimal(rng.randint(1, max(1, room))) / 10
                venue.trace.append(f"fill TP {str(tp.client_order_id)[-3:]} {amount}")
                k = live.kernel
                k.exec_engine.process(
                    TestEventStubs.order_filled(
                        tp,
                        instrument=k.cache.instrument(live.iid),
                        account_id=wire._ACCOUNT,
                        venue_order_id=tp.venue_order_id,
                        trade_id=TradeId(f"tp{step}"),
                        position_id=pos.id,
                        last_qty=Quantity.from_str(f"{amount:.3f}"),
                        last_px=tp.price,
                    )
                )
                if amount == Decimal(str(tp.leaves_qty)):
                    venue.book.pop(str(tp.client_order_id), None)
            elif act == "trail":
                trigger += 10
                stops = [
                    o
                    for o in live.strategy._protective_orders()
                    if o.order_type == OrderType.STOP_MARKET
                ]
                new = live.strategy.order_factory.stop_market(
                    live.iid,
                    OrderSide.SELL,
                    pos.quantity,
                    trigger_price=Price.from_str(f"{trigger}.0"),
                    reduce_only=True,
                )
                venue.trace.append(f"trail to {trigger}")
                live.strategy._replace_protective(stops, new, trail=True)
            elif act == "repair" and live.held is None and not unsettled(live):
                side = Decimal(str(pos.quantity))
                report = repair(live.strategy, owned=side, memo=memo)
                venue.trace.append(f"repair {report.state} {report.sent}")
            await quick(live)
        # everything still out is answered (accepted), then the node-like repair passes
        venue.auto = True
        for _ in range(6):
            for req in list(venue.pending):
                venue.release(req, True)
            await quick(live, 2)
            pos = _pos(live)
            if pos is not None and live.held is None and not unsettled(live):
                repair(live.strategy, owned=Decimal(str(pos.quantity)), memo=memo)
        await live.drain()
        pos = _pos(live)
        stops = sorted(str(o.leaves_qty) for o in venue.legs(OrderType.STOP_MARKET))
        tps = sorted(str(o.leaves_qty) for o in venue.legs(OrderType.LIMIT))
        q = None if pos is None else str(pos.quantity)
        problems = list(hard)
        if live.held is None and refusals == 0 and pos is not None:
            if stops != [q]:
                problems.append(f"no convergence: pos {q} stops {stops}")
            if tps != [q]:
                problems.append(f"no convergence: pos {q} targets {tps}")
        assert not problems, "\n".join([*problems, *venue.trace])


def book(venue: Venue, kind: Any = OrderType.STOP_MARKET) -> list[tuple[str, str]]:
    """Legs of ``kind`` resting on the venue: (leaves, trigger or price)."""
    return sorted(
        (str(o.leaves_qty), str(o.trigger_price if o.has_trigger_price else o.price))
        for o in venue.legs(kind)
    )


def out(venue: Venue, verb: str, qty: str | None = None, kind: Any = None) -> list[dict[str, Any]]:
    return [
        r
        for r in venue.pending
        if r["verb"] == verb
        and r["order"] is not None
        and (qty is None or str(r["order"].quantity) == qty)
        and (kind is None or r["order"].order_type == kind)
    ]


async def answer(live: Any, venue: Venue, reqs: list[dict[str, Any]], ok: bool = True) -> None:
    for req in reqs:
        venue.release(req, ok)
    await quick(live, 2)


async def flush(live: Any, venue: Venue) -> None:
    venue.auto = True
    for _ in range(6):
        for req in list(venue.pending):
            venue.release(req, True)
        await quick(live, 2)
    await live.drain()


@pytest.mark.parametrize("new_stop", ["in-flight", "accepted"])
@pytest.mark.parametrize(
    "delete_first", [True, False], ids=["delete-refused-then-accept", "accept-then-delete"]
)
async def test_late_answer_of_the_previous_position_keeps_the_new_stop(
    delete_first: bool, new_stop: str
) -> None:
    """Long 1.000 closes in two pieces (0.400, 0.600): the 0.600 stop replacement is out when the
    position goes flat. A new long 1.000 opens before Binance's answer is handled. The new
    position must end with a resting stop of 1.000. No hold anywhere."""
    async with wire._live(strategy=wire._compiled()) as live:
        venue = Venue(live)
        watch_cancels(live, venue, [])
        market(live, "BUY", "1.000", reduce_only=False, opens=True, n=0)
        await quick(live, 3)
        assert book(venue) == [("1.000", "9000.0")]
        venue.auto = False
        market(live, "SELL", "0.400", reduce_only=True, opens=False, n=1)
        await quick(live, 2)
        market(live, "SELL", "0.600", reduce_only=True, opens=False, n=2)
        await quick(live, 2)
        assert _pos(live) is None
        late = out(venue, "POST", "0.600", OrderType.STOP_MARKET)
        if delete_first:  # every DELETE of the flat cleanup is answered before the late POST answer
            await answer(live, venue, out(venue, "DELETE"))
        else:  # the old legs' DELETEs are answered; the replacement's own DELETE waits behind its POST
            await answer(
                live,
                venue,
                [r for r in out(venue, "DELETE") if str(r["order"].quantity) == "1.000"],
            )
        market(live, "BUY", "1.000", reduce_only=False, opens=True, n=3)
        await quick(live, 2)
        if new_stop == "accepted":  # the new position's own legs are answered first
            await answer(live, venue, out(venue, "POST", "1.000"))
        await answer(live, venue, late)  # the previous position's stop answer arrives now
        await flush(live, venue)
        assert any(q == "1.000" for q, _ in book(venue)), book(venue)


@pytest.mark.parametrize("hold", [True, False], ids=["hold", "no-hold"])
async def test_leg_with_its_own_cancel_out_is_not_kept_over_the_resting_one(hold: bool) -> None:
    """One position. The first stop (1.000) is unanswered; a partial close sends the 0.600
    replacement, accepted first, so the unanswered 1.000 is cancelled. The position regrows to
    1.000; the 1.000's late ACCEPTED arrives (its DELETE still out). Then its DELETE lands."""
    async with wire._live(strategy=wire._compiled()) as live:
        venue = Venue(live)
        watch_cancels(live, venue, [])
        venue.auto = False
        market(live, "BUY", "1.000", reduce_only=False, opens=True, n=0)
        await quick(live, 3)
        market(live, "SELL", "0.400", reduce_only=True, opens=False, n=1)
        await quick(live, 2)
        await answer(live, venue, out(venue, "POST", "0.600", OrderType.STOP_MARKET))
        market(live, "BUY", "0.400", reduce_only=False, opens=False, n=2)
        await quick(live, 2)
        await answer(live, venue, out(venue, "POST", "1.000", OrderType.STOP_MARKET))
        if hold:
            live.held = wire.H  # the hold latches here: nothing more can leave
        await answer(live, venue, out(venue, "DELETE", kind=OrderType.STOP_MARKET))
        gap = book(venue)  # right after both DELETEs landed
        await flush(live, venue)
        assert gap and book(venue), (gap, book(venue))


async def test_a_late_refused_target_never_reprices_the_new_position() -> None:
    """A target replacement of the previous position is refused after a new long opened at another
    price: the one retry must not move the new position's target to the old position's price."""
    async with wire._live(strategy=wire._compiled()) as live:
        venue = Venue(live)
        watch_cancels(live, venue, [])
        market(live, "BUY", "1.000", reduce_only=False, opens=True, n=0)
        await quick(live, 3)
        venue.auto = False
        market(live, "SELL", "0.400", reduce_only=True, opens=False, n=1)
        await quick(live, 2)
        market(live, "SELL", "0.600", reduce_only=True, opens=False, n=2)
        await quick(live, 2)
        late = out(venue, "POST", "0.600", OrderType.LIMIT)
        await answer(live, venue, out(venue, "DELETE"))
        market(live, "BUY", "1.000", reduce_only=False, opens=True, n=3, px="12000.0")
        await quick(live, 2)
        await answer(
            live, venue, [r for r in venue.pending if r["verb"] == "POST" and r not in late]
        )
        await answer(live, venue, late, ok=False)
        await flush(live, venue)
        assert book(venue, OrderType.LIMIT) == [("1.000", "13200.0")], book(venue, OrderType.LIMIT)


@pytest.mark.parametrize("stale_first", [True, False], ids=["stale-first", "own-first"])
async def test_legs_unsent_when_the_position_closes_never_price_the_next_one(
    stale_first: bool,
) -> None:
    """Both closing fills arrive together: the 0.600 legs built after the first are not sent yet
    when the second closes the position. Binance accepts them while a long opened at 12000 is on,
    which then grows: its legs must keep its own levels."""
    async with wire._live(strategy=wire._compiled()) as live:
        venue = Venue(live)
        hard: list[str] = []
        watch_cancels(live, venue, hard)
        market(live, "BUY", "1.000", reduce_only=False, opens=True, n=0)
        await quick(live, 3)
        venue.auto = False
        market(live, "SELL", "0.400", reduce_only=True, opens=False, n=1)
        market(live, "SELL", "0.600", reduce_only=True, opens=False, n=2)
        await quick(live, 2)
        stale = out(venue, "POST", "0.600")
        assert _pos(live) is None and len(stale) == 2
        await answer(live, venue, out(venue, "DELETE"))
        market(live, "BUY", "0.500", reduce_only=False, opens=True, n=3, px="12000.0")
        await quick(live, 2)
        market(live, "BUY", "0.400", reduce_only=False, opens=False, n=4, px="12000.0")
        await quick(live, 2)
        own = [r for r in venue.pending if r["verb"] == "POST" and r not in stale]
        for group in (stale, own) if stale_first else (own, stale):
            await answer(live, venue, group)
        await flush(live, venue)
        assert not hard
        assert book(venue) == [("0.900", "10800.0")]
        assert book(venue, OrderType.LIMIT) == [("0.900", "13200.0")]
