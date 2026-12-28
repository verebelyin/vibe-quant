"""A venue hold at the wire never leaves an open position without its stop (design arch-5wa7l-1).

Every protective resize goes to Binance FIRST: the new stop/target is POSTed, and the old leg
is cancelled only once the venue accepted its replacement. A hold latched between the two
writes therefore strands a cancel, never the leg (bead vibe-quant-5wa7l, T1).

Harness: the paper wire-gate harness of ``test_paper_wire_gate`` -- a real NautilusTrader
``TradingNode`` with the real Binance adapter over a recording transport.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from tests.unit import test_paper_wire_gate as wire
from tests.unit.test_audit_paper_node import seeded as seeded  # noqa: F401  # fixture
from tests.unit.test_paper_wire_gate import (  # noqa: F401  # autouse: no sockets
    _real_send_to_fake_transport,
)

if TYPE_CHECKING:
    from tests.unit.test_paper_wire_gate import _Live


def _stubs() -> Any:
    """NT's event stubs (``test_paper_wire_gate`` imports, never re-exports them)."""
    from nautilus_trader.test_kit.stubs.events import TestEventStubs

    return TestEventStubs


async def _protected_long(live: _Live) -> None:
    """An adopted long 1.000 with its own resting SL @ 9000 and TP @ 11000."""
    live.venue = wire._healthy_venue(live, fill=False)  # type: ignore[attr-defined]
    wire._accept_cancels(live)
    await wire._long(live)
    live.sl_tp()


def _latch_after_nth_write(live: _Live, paper: object, n: int) -> dict[str, bool]:
    """Armable latch: the n-th non-GET request after arming passes the transport (its final
    gate check already succeeded), then the venue holds. Returns the arming flag."""
    armed = {"on": False}
    seen = {"n": 0}
    fake = live.transport.request

    async def request(method: object, url: str, **kwargs: object) -> object:
        out = await fake(method, url, **kwargs)
        if armed["on"] and not str(method).endswith("GET"):
            seen["n"] += 1
            if seen["n"] == n and paper._venue_hold() is None:  # type: ignore[attr-defined]
                paper._latch(wire.H, kind="test")  # type: ignore[attr-defined]
        return out

    live.transport.request = request  # type: ignore[method-assign,assignment]
    return armed


def _latch_after_stop_delete(live: _Live, paper: object) -> None:
    """The reviewer's B1 hook (probe file, not the harness module): the venue holds right after
    a conditional-order DELETE leaves. On fixed code no DELETE precedes its replacement's
    ACCEPTED, so the hold can only latch after the new stop already rests."""
    from urllib.parse import urlparse

    fake = live.transport.request

    async def request(method: object, url: str, **kwargs: object) -> object:
        out = await fake(method, url, **kwargs)
        if str(method).endswith("DELETE") and urlparse(url).path == "/fapi/v1/algoOrder":
            paper._latch(wire.H, kind="test")  # type: ignore[attr-defined]
        return out

    live.transport.request = request  # type: ignore[method-assign,assignment]


def _outcome(
    live: _Live,
) -> tuple[list[tuple[str, str]], list[str], list[tuple[str, str]], list[tuple[str, str]]]:
    """(writes, open position quantities, STOP_MARKET (qty, status), LIMIT (qty, status))."""
    positions = [str(pos.quantity) for pos in live.kernel.cache.positions_open()]
    stops = [
        (str(o.quantity), o.status.name)
        for o in live.kernel.cache.orders()
        if o.order_type.name == "STOP_MARKET"
    ]
    limits = [
        (str(o.quantity), o.status.name)
        for o in live.kernel.cache.orders()
        if o.order_type.name == "LIMIT"
    ]
    return live.transport.writes(), positions, stops, limits


async def _partial_exit(live: _Live, paper: object) -> object:
    """The exit close leaves for the long 1.000; its unknown first fill is the test's."""
    assert wire._agree(paper) is True  # type: ignore[arg-type]
    await wire._settle(live, paper)  # type: ignore[arg-type]
    for minute, close in enumerate(["10000.0", "10000.0", "10200.0"], 1):
        wire._bar(live, close, minute)
    await wire._settle(live, paper)  # type: ignore[arg-type]
    [close] = live.venue  # type: ignore[attr-defined]
    return close


def _reject_algo_posts(live: _Live) -> list[str]:
    """Binance answering every conditional-order POST with the venue's ``-2010`` rejection.
    Returns the ids it refused; every other request reaches the recording fake."""
    from types import SimpleNamespace
    from urllib.parse import parse_qs, urlparse

    fake = live.transport.request
    refused: list[str] = []

    async def request(method: object, url: str, **kwargs: object) -> object:
        if str(method).endswith("POST") and urlparse(url).path == "/fapi/v1/algoOrder":
            cids = parse_qs(urlparse(url).query).get("clientAlgoId") or [""]
            refused.append(cids[0])
            live.transport.calls.append(("POST", "/fapi/v1/algoOrder"))
            body = json.dumps({"code": -2010, "msg": "test venue reject"}).encode()
            return SimpleNamespace(status=400, body=body, headers={})
        return await fake(method, url, **kwargs)

    live.transport.request = request  # type: ignore[method-assign,assignment]
    return refused


async def test_partial_close_preserves_stop_if_hold_latches_at_resize(
    seeded: dict[str, object],
) -> None:
    """R1b (reviewer probe B1): the latch arms on the STOP DELETE, which no longer precedes its
    replacement's ACCEPTED, so the hook can only fire after the new stop was accepted. The
    remaining 0.600 is covered by an accepted stop of at least its size."""
    async with wire._restarted(seeded, _protected_long, strategy=wire._exiting()) as (paper, live):
        close = await _partial_exit(live, paper)
        _latch_after_stop_delete(live, paper)
        wire._close_fill(live, close, qty="0.400", px="10200.0")
        await wire._settle(live, paper)
        writes, positions, stops, _limits = _outcome(live)

    covered = [(qty, state) for qty, state in stops if state == "ACCEPTED"]
    assert positions == ["0.600"], positions
    assert any(float(qty) >= 0.600 for qty, _state in covered), (writes, stops)
    # The hook fires on the DELETE of S, which now only follows S' being ACCEPTED: the DELETE
    # that leaves is S's own, never before its replacement rests.
    assert writes[:2] == [("POST", "/fapi/v1/order"), ("POST", "/fapi/v1/algoOrder")], writes
    assert [verb for verb, path in writes if path == "/fapi/v1/algoOrder"] == [
        "POST",
        "DELETE",
    ], writes


async def test_partial_close_resizes_post_first(seeded: dict[str, object]) -> None:
    """R1c: on a healthy venue both legs are resized POST first, DELETE after the ack: the
    final state is one 0.600 stop and one 0.600 target accepted, the 1.000 pair cancelled, and
    every DELETE follows the POST of the leg it replaces."""
    async with wire._restarted(seeded, _protected_long, strategy=wire._exiting()) as (paper, live):
        close = await _partial_exit(live, paper)
        wire._close_fill(live, close, qty="0.400", px="10200.0")
        await wire._settle(live, paper)
        writes, positions, stops, limits = _outcome(live)

    assert positions == ["0.600"], positions
    assert sorted(stops) == [("0.600", "ACCEPTED"), ("1.000", "CANCELED")], stops
    assert sorted(limits) == [("0.600", "ACCEPTED"), ("1.000", "CANCELED")], limits
    assert writes[:2] == [("POST", "/fapi/v1/order"), ("POST", "/fapi/v1/algoOrder")], writes
    # Each DELETE of a replaced leg comes after that leg's replacement POST.
    algo = [verb for verb, path in writes if path == "/fapi/v1/algoOrder"]
    order = [verb for verb, path in writes if path == "/fapi/v1/order"][1:]
    assert algo == ["POST", "DELETE"], writes
    assert order == ["POST", "DELETE"], writes


async def test_rejected_replacement_keeps_old_stop(seeded: dict[str, object]) -> None:
    """R1d: the venue refuses the 0.600 stop (-2010). The 1.000 stop still rests and no cancel
    of it ever leaves. The warning naming the rejected replacement and the kept stop is the
    template's own ``self.log`` call -- NT's Rust logger, which pytest cannot capture; its text
    is pinned by ``test_the_refused_replacement_is_logged_and_keeps_the_leg`` instead."""
    from nautilus_trader.model.events import OrderRejected

    async with wire._restarted(seeded, _protected_long, strategy=wire._exiting()) as (paper, live):
        close = await _partial_exit(live, paper)
        refused = _reject_algo_posts(live)
        wire._close_fill(live, close, qty="0.400", px="10200.0")
        await wire._settle(live, paper)
        writes, positions, stops, _limits = _outcome(live)
        rejected = [o for o in live.kernel.cache.orders() if o.order_type.name == "STOP_MARKET"]
        reasons = wire._reasons(rejected[-1], OrderRejected)

    assert refused, "the venue was asked for the replacement"
    assert positions == ["0.600"], positions
    assert ("1.000", "ACCEPTED") in stops, stops
    assert not any(verb == "DELETE" and path == "/fapi/v1/algoOrder" for verb, path in writes), (
        writes
    )
    # retry once for the latest size, then stop: exactly two refused 0.600 stops
    assert [leg for leg in stops if leg[1] == "REJECTED"] == [("0.600", "REJECTED")] * 2, stops
    assert reasons, "the replacement was rejected by the venue"


async def test_hold_before_resize_keeps_oversized_stop(seeded: dict[str, object]) -> None:
    """R1e: the hold latches while the close is out, so every later resize write is refused at
    the wire. The 0.600 position keeps its 1.000 stop: oversized and reduce-only, INV holds.
    (The refused 0.600 legs are NT's REJECTED records of writes that never reached Binance.)"""
    async with wire._restarted(seeded, _protected_long, strategy=wire._exiting()) as (paper, live):
        close = await _partial_exit(live, paper)
        paper._latch(wire.H, kind="test")  # latched with the close out, before any resize
        wire._close_fill(live, close, qty="0.400", px="10200.0")
        await wire._settle(live, paper)
        writes, positions, stops, _limits = _outcome(live)

    assert positions == ["0.600"], positions
    assert [leg for leg in stops if leg[1] == "ACCEPTED"] == [("1.000", "ACCEPTED")], stops
    assert writes == [("POST", "/fapi/v1/order")], writes


async def test_tp_part_fill_hold_keeps_stop(seeded: dict[str, object]) -> None:
    """R2: a partial target fill (0.400 of 1.000) takes the same resize handler as a partial
    close. Under the hold after the stop's replacement POST, the 0.600 stop rests and the old
    1.000 stop stays accepted: the remaining 0.600 is protected."""
    async with wire._restarted(seeded, _protected_long, strategy=wire._exiting()) as (paper, live):
        assert wire._agree(paper) is True
        await wire._settle(live, paper)
        [tp] = [o for o in live.kernel.cache.orders() if o.order_type.name == "LIMIT"]
        armed = _latch_after_nth_write(live, paper, 1)  # 1 = the stop replacement's POST
        armed["on"] = True
        wire._close_fill(live, tp, qty="0.400", px="11000.0")
        await wire._settle(live, paper)
        writes, positions, stops, _limits = _outcome(live)

    assert positions == ["0.600"], positions
    assert any(qty == "0.600" and state == "ACCEPTED" for qty, state in stops), (
        writes,
        stops,
    )
    assert ("1.000", "ACCEPTED") in stops, stops
    assert not any(verb == "DELETE" for verb, _path in writes), writes


async def test_partial_close_hold_after_replacement_post_keeps_old_stop(
    seeded: dict[str, object],
) -> None:
    """R1: the close fills 0.400 of 1.000 and the venue holds right after the replacement
    stop's POST. The new 0.600 stop is on Binance, the old 1.000 one was never cancelled, and
    nothing else leaves -- before, the DELETE went first and the hold refused the POST."""
    async with wire._restarted(seeded, _protected_long, strategy=wire._exiting()) as (paper, live):
        close = await _partial_exit(live, paper)
        armed = _latch_after_nth_write(live, paper, 1)  # 1 = the stop replacement's POST
        armed["on"] = True
        wire._close_fill(live, close, qty="0.400", px="10200.0")
        await wire._settle(live, paper)
        writes, positions, stops, _limits = _outcome(live)

    assert writes == [("POST", "/fapi/v1/order"), ("POST", "/fapi/v1/algoOrder")], writes
    assert positions == ["0.600"], positions
    assert ("1.000", "ACCEPTED") in stops, stops
    assert not any(verb == "DELETE" for verb, _path in writes), writes


async def test_entry_growth_hold_keeps_small_stop(seeded: dict[str, object]) -> None:
    """R3 (P4): one entry order fills 0.400 then 0.600. The 0.400 stop is undersized (design K5:
    the hold leaves no write possible), but it is only cancelled once its 1.000 replacement was
    accepted; with the hold right after that POST the 0.400 stop still rests and S'(1.000) is on
    Binance."""
    from nautilus_trader.model.enums import OrderSide
    from nautilus_trader.model.identifiers import TradeId
    from nautilus_trader.model.objects import Price, Quantity

    async def adopted(live: _Live) -> None:
        live.venue = wire._healthy_venue(live, fill=False)  # type: ignore[attr-defined]
        wire._accept_cancels(live)

    async with wire._restarted(seeded, adopted, strategy=wire._compiled()) as (paper, live):
        assert wire._agree(paper) is True
        await wire._settle(live, paper)
        entry = live.accepted(
            live.strategy.order_factory.market(live.iid, OrderSide.BUY, Quantity.from_str("1.000"))
        )
        live.kernel.exec_engine.process(
            _stubs().order_filled(
                entry,
                instrument=live.kernel.cache.instrument(live.iid),
                account_id=wire._ACCOUNT,
                last_qty=Quantity.from_str("0.400"),
                last_px=Price.from_str("10000.0"),
            )
        )
        await wire._settle(live, paper)
        armed = _latch_after_nth_write(live, paper, 1)  # 1 = S'(1.000)'s POST
        armed["on"] = True
        live.kernel.exec_engine.process(
            _stubs().order_filled(
                entry,
                instrument=live.kernel.cache.instrument(live.iid),
                account_id=wire._ACCOUNT,
                trade_id=TradeId("E-second-piece"),
                last_qty=Quantity.from_str("0.600"),
                last_px=Price.from_str("10000.0"),
            )
        )
        await wire._settle(live, paper)
        writes, positions, stops, _limits = _outcome(live)

    assert positions == ["1.000"], positions
    assert any(qty == "1.000" and state == "ACCEPTED" for qty, state in stops), (writes, stops)
    assert ("0.400", "ACCEPTED") in stops, stops
    assert not any(verb == "DELETE" and path == "/fapi/v1/algoOrder" for verb, path in writes), (
        writes
    )


def _trailing_exit(exit_expression: str) -> Any:
    """The reviewer's B2 probe (``rev-exit-1-probes.py``): 1m, ATR(3) trailing stop and one
    long exit. The trail trails the long while the exit signal fires on the same bars."""
    from vibe_quant.dsl.compiler import StrategyCompiler
    from vibe_quant.dsl.parser import validate_strategy_dict

    dsl = validate_strategy_dict(
        {
            "name": "trailing_exit_probe",
            "timeframe": "1m",
            "indicators": {"atr": {"type": "ATR", "period": 3}},
            "entry_conditions": {"long": ["close > 0"]},
            "exit_conditions": {"long": [exit_expression]},
            "stop_loss": {"type": "atr_trailing", "atr_multiplier": 2.0, "indicator": "atr"},
            "take_profit": {"type": "fixed_pct", "percent": 10.0},
        }
    )
    module = StrategyCompiler().compile_to_module(dsl)
    config = module.TrailingExitProbeConfig.parse(
        # protection_post_first: the paper node's own setting (backtests keep it off)
        '{"instrument_id":"BTCUSDT-PERP.BINANCE","order_id_tag":"000","protection_post_first":true}',
    )
    return module.TrailingExitProbeStrategy(config=config)


async def test_trailing_stop_survives_hold_during_unfilled_signal_exit(
    seeded: dict[str, object],
) -> None:
    """R5 (reviewer probe B2): the exit signal and a ready ATR trail fire on the same bar.
    The close leaves alone -- the trail is skipped while the strategy's own reduce-only
    MARKET close is still open -- so the hold that latches after that first write strands
    nothing: the long 1.000 keeps its ORIGINAL accepted stop."""
    strategy = _trailing_exit("close > 10100")
    async with wire._restarted(seeded, _protected_long, strategy=strategy) as (paper, live):
        assert wire._agree(paper) is True
        await wire._settle(live, paper)
        wire._bar(live, "10000.0", 1)
        wire._bar(live, "10000.0", 2)
        await wire._settle(live, paper)
        assert _outcome(live)[:3] == ([], ["1.000"], [("1.000", "ACCEPTED")])
        armed = _latch_after_nth_write(live, paper, 1)  # 1 = the close POST
        armed["on"] = True
        wire._bar(live, "10200.0", 3)
        await wire._settle(live, paper)
        writes, positions, stops, _limits = _outcome(live)

    assert writes == [("POST", "/fapi/v1/order")], writes
    assert positions == ["1.000"], positions
    assert stops == [("1.000", "ACCEPTED")], stops


async def test_trail_move_posts_first(seeded: dict[str, object]) -> None:
    """R4c (P5 healthy): the trail tightens POST first and cancels the old stop only after
    the venue accepted the new leg. Final: one ACCEPTED stop at the new trigger, the 9000
    stop CANCELED, and the DELETE after the POST."""
    strategy = _trailing_exit("close > 99999")  # no exit: the trail alone moves
    async with wire._restarted(seeded, _protected_long, strategy=strategy) as (paper, live):
        assert wire._agree(paper) is True
        await wire._settle(live, paper)
        for minute, close in enumerate(["10000.0", "10000.0", "10050.0"], 1):
            wire._bar(live, close, minute)
        await wire._settle(live, paper)
        writes, positions, stops, _limits = _outcome(live)
        legs = sorted(
            (float(o.trigger_price), o.status.name)
            for o in live.kernel.cache.orders()
            if o.order_type.name == "STOP_MARKET"
        )

    assert writes == [("POST", "/fapi/v1/algoOrder"), ("DELETE", "/fapi/v1/algoOrder")], writes
    assert positions == ["1.000"], positions
    assert sorted(stops) == [("1.000", "ACCEPTED"), ("1.000", "CANCELED")], stops
    assert legs[0] == (9000.0, "CANCELED"), legs
    made = float(strategy.instrument.make_price(strategy._trailing_best_sl))
    assert legs[1] == (made, "ACCEPTED") and made > 9000.0, legs


async def test_trail_move_hold_keeps_old_stop(seeded: dict[str, object]) -> None:
    """R4 (P5): the ATR trail tightens and the venue holds right after the new stop's POST.
    The new stop is on Binance, the old 9000 one was never cancelled, and the position stays
    1.000 long: before, the DELETE went first and the hold stranded the stop."""
    strategy = _trailing_exit("close > 99999")  # no exit: the trail alone moves
    async with wire._restarted(seeded, _protected_long, strategy=strategy) as (paper, live):
        assert wire._agree(paper) is True
        await wire._settle(live, paper)
        wire._bar(live, "10000.0", 1)
        wire._bar(live, "10000.0", 2)
        await wire._settle(live, paper)
        armed = _latch_after_nth_write(live, paper, 1)  # 1 = the trail's stop POST
        armed["on"] = True
        wire._bar(live, "10050.0", 3)
        await wire._settle(live, paper)
        writes, positions, stops, _limits = _outcome(live)
        legs = sorted(
            (float(o.trigger_price), o.status.name)
            for o in live.kernel.cache.orders()
            if o.order_type.name == "STOP_MARKET"
        )

    assert writes == [("POST", "/fapi/v1/algoOrder")], writes
    assert positions == ["1.000"], positions
    assert sorted(stops) == [("1.000", "ACCEPTED"), ("1.000", "ACCEPTED")], stops
    assert legs[0] == (9000.0, "ACCEPTED"), legs
    assert legs[1][1] == "ACCEPTED" and legs[1][0] > 9000.0, legs


async def test_rejected_trail_rolls_back_best(seeded: dict[str, object]) -> None:
    """R4b (P5 reject): the venue refuses the trail's replacement (-2010). The old stop
    still rests, the best level rolls back to its trigger, and the next tighter bar may
    tighten again -- exactly one POST, no cancel of the stop that was kept."""
    strategy = _trailing_exit("close > 99999")
    async with wire._restarted(seeded, _protected_long, strategy=strategy) as (paper, live):
        assert wire._agree(paper) is True
        await wire._settle(live, paper)
        wire._bar(live, "10000.0", 1)
        wire._bar(live, "10000.0", 2)
        await wire._settle(live, paper)
        refused = _reject_algo_posts(live)
        wire._bar(live, "10050.0", 3)
        await wire._settle(live, paper)
        _writes, positions, stops, _limits = _outcome(live)
        best = strategy._trailing_best_sl
        before = live.transport.writes()
        wire._bar(live, "10100.0", 4)
        await wire._settle(live, paper)
        after = live.transport.writes()

    assert refused, "the venue was asked for the replacement"
    assert positions == ["1.000"], positions
    accepted = [state for _qty, state in stops if state == "ACCEPTED"]
    assert accepted == ["ACCEPTED"], stops
    assert any(state == "REJECTED" for _qty, state in stops), stops
    assert best == 9000.0, best
    assert after[len(before) :] == [("POST", "/fapi/v1/algoOrder")], after
    assert not any(verb == "DELETE" and path == "/fapi/v1/algoOrder" for verb, path in after), after


async def test_held_trail_replacement_is_not_retried(seeded: dict[str, object]) -> None:
    """R-5wa7l-2: a trail replacement the WIRE refuses (the venue hold latches before bar 3)
    takes no coalescing retry. Bar 3 makes exactly ONE attempt, the best level rolls back to
    the 9000 stop that still rests, and bar 4's tighter level is the one new attempt.

    A refused trail is not T1's resize retry case: the resize retry covers a size change the
    position still needs, while a trail that lost its bar simply waits for the next tighter
    one. Both refusals never reach the transport: NT files one REJECTED leg per attempt."""
    strategy = _trailing_exit("close > 99999")

    def attempts() -> list[tuple[str, str]]:
        """Every STOP_MARKET leg NT filed, REJECTED included (a reject closes the order)."""
        return [
            (str(o.quantity), o.status.name)
            for o in live.kernel.cache.orders()
            if o.order_type.name == "STOP_MARKET"
        ]

    async with wire._restarted(seeded, _protected_long, strategy=strategy) as (paper, live):
        assert wire._agree(paper) is True
        await wire._settle(live, paper)
        wire._bar(live, "10000.0", 1)
        wire._bar(live, "10000.0", 2)
        await wire._settle(live, paper)
        attempts_before = len(attempts())
        paper._latch(wire.H, kind="test")
        wire._bar(live, "10050.0", 3)
        await wire._settle(live, paper)
        bar3_attempts = attempts()[attempts_before:]
        best_after_bar3 = strategy._trailing_best_sl
        wire._bar(live, "10100.0", 4)  # tighter: the one new attempt
        await wire._settle(live, paper)
        bar4_attempts = attempts()[attempts_before + len(bar3_attempts) :]

    assert bar3_attempts == [("1.000", "REJECTED")], bar3_attempts
    assert best_after_bar3 == 9000.0, best_after_bar3
    assert bar4_attempts == [("1.000", "REJECTED")], bar4_attempts


def _silent_close(live: _Live) -> None:
    """Binance that takes the reduce-only market close's POST and never answers it: no
    user-stream event follows, so the order stays SUBMITTED at the venue."""
    from types import SimpleNamespace
    from urllib.parse import parse_qs, urlparse

    fake = live.transport.request

    async def request(method: object, url: str, **kwargs: object) -> object:
        path = urlparse(url).path
        if str(method).endswith("POST") and path == "/fapi/v1/order":
            from nautilus_trader.model.identifiers import ClientOrderId

            query = parse_qs(urlparse(url).query)
            cid = (query.get("newClientOrderId") or [""])[0]
            order = live.kernel.cache.order(ClientOrderId(cid))
            live.transport.calls.append(("POST", path))
            body = json.dumps(
                {
                    "symbol": "BTCUSDT",
                    "side": order.side.name,
                    "positionSide": "BOTH",
                    "timeInForce": "GTC",
                    "reduceOnly": True,
                    "orderId": 700,
                    "clientOrderId": cid,
                    "price": "0",
                    "origQty": str(order.quantity),
                    "executedQty": "0",
                    "status": "NEW",
                    "type": order.order_type.name,
                }
            ).encode()
            return SimpleNamespace(status=200, body=body, headers={})
        return await fake(method, url, **kwargs)

    live.transport.request = request  # type: ignore[method-assign,assignment]


async def test_trail_resumes_after_unfilled_close(seeded: dict[str, object]) -> None:
    """R5b (P6): the exit's IOC close is accepted but expires unfilled on a healthy venue.
    The trail resumes on the next bar -- that bar POSTS the new stop, then DELETEs the old
    one only after its ack -- and the position keeps one accepted stop at the tight trigger."""
    strategy = _trailing_exit("close between 10150 10250")  # fires on bar 3 only
    async with wire._restarted(seeded, _protected_long, strategy=strategy) as (paper, live):
        assert wire._agree(paper) is True
        await wire._settle(live, paper)
        wire._bar(live, "10000.0", 1)
        wire._bar(live, "10000.0", 2)
        wire._bar(live, "10200.0", 3)
        await wire._settle(live, paper)
        [close] = [
            o
            for o in live.kernel.cache.orders()
            if o.is_reduce_only and o.order_type.name == "MARKET" and not o.is_closed
        ]
        before = live.transport.writes()
        live.kernel.exec_engine.process(_stubs().order_expired(close))
        await wire._settle(live, paper)
        wire._bar(live, "10300.0", 4)  # tighter; the exit band no longer matches
        await wire._settle(live, paper)
        writes = live.transport.writes()[len(before) :]
        positions, stops, _limits = _outcome(live)[1:]
        legs = sorted(
            (float(o.trigger_price), o.status.name)
            for o in live.kernel.cache.orders()
            if o.order_type.name == "STOP_MARKET"
        )

    assert writes == [("POST", "/fapi/v1/algoOrder"), ("DELETE", "/fapi/v1/algoOrder")], writes
    assert positions == ["1.000"], positions
    assert sorted(stops) == [("1.000", "ACCEPTED"), ("1.000", "CANCELED")], stops
    assert legs[0] == (9000.0, "CANCELED"), legs
    made = float(strategy.instrument.make_price(strategy._trailing_best_sl))
    assert legs[1] == (made, "ACCEPTED") and made > 9000.0, legs


async def test_trail_waits_while_close_in_flight(seeded: dict[str, object]) -> None:
    """R5c (P6): the close's POST goes out unanswered (the venue never sends an acceptance)
    and stays SUBMITTED across the next bar. That next bar tightens the trail on a healthy
    venue, but sends no conditional-order write: the close is still the one owning the exit."""
    strategy = _trailing_exit("close between 10150 10250")  # fires on bar 3 only
    async with wire._restarted(seeded, _protected_long, strategy=strategy) as (paper, live):
        assert wire._agree(paper) is True
        await wire._settle(live, paper)
        _silent_close(live)
        wire._bar(live, "10000.0", 1)
        wire._bar(live, "10000.0", 2)
        wire._bar(live, "10200.0", 3)
        await wire._settle(live, paper)
        before = live.transport.writes()

        def closes() -> list[str]:
            """Status of every reduce-only MARKET order (the sole one is the exit close)."""
            return [
                o.status.name
                for o in live.kernel.cache.orders()
                if o.is_reduce_only and o.order_type.name == "MARKET"
            ]

        before_bar4 = closes()
        wire._bar(live, "10300.0", 4)  # tighter; the exit band no longer matches
        await wire._settle(live, paper)
        at_bar4 = closes()
        writes = live.transport.writes()[len(before) :]
        positions, stops, _limits = _outcome(live)[1:]

    assert before == [("POST", "/fapi/v1/order")], before
    # the sole close is reduce-only and still out, unanswered, when bar 4 runs
    assert before_bar4 == at_bar4 == ["SUBMITTED"], (before_bar4, at_bar4)
    assert writes == [], writes
    assert positions == ["1.000"], positions
    assert stops == [("1.000", "ACCEPTED")], stops


def _hold_first_stop_post(live: _Live, *, refuse: bool) -> tuple[Any, Any]:
    """The reviewer's overlap hook (board #9383/#9384): the FIRST conditional-order POST after
    arming waits for ``release``; then the venue refuses it (``-2010``) or answers normally.
    Returns (posted, release) events."""
    import asyncio
    from types import SimpleNamespace
    from urllib.parse import urlparse

    fake = live.transport.request
    posted, release = asyncio.Event(), asyncio.Event()

    async def request(method: object, url: str, **kwargs: object) -> object:
        path = urlparse(url).path
        if not posted.is_set() and str(method).endswith("POST") and path == "/fapi/v1/algoOrder":
            posted.set()
            await release.wait()
            if refuse:
                live.transport.calls.append(("POST", path))
                body = json.dumps({"code": -2010, "msg": "test refused trail"}).encode()
                return SimpleNamespace(status=400, body=body, headers={})
        return await fake(method, url, **kwargs)

    live.transport.request = request  # type: ignore[method-assign,assignment]
    return posted, release


def _stops_in(live: _Live, status: str) -> list[tuple[str, float]]:
    """STOP_MARKET legs in ``status`` as (qty, trigger), sorted."""
    return sorted(
        (str(o.quantity), float(o.trigger_price))
        for o in live.kernel.cache.orders()
        if o.order_type.name == "STOP_MARKET" and o.status.name == status
    )


@pytest.mark.parametrize("refuse", [True, False], ids=["rejected", "accepted"])
async def test_tp_partial_fill_during_trail_post_resizes_the_accepted_stop(
    seeded: dict[str, object], refuse: bool
) -> None:
    """B1 (INV-T): the trail's 1.000 POST is still unanswered when the TP partially fills 0.400.
    The resize waits for the trail to settle and then uses the ACCEPTED stop's trigger: 9000
    when Binance refused the trail, the trail's own trigger when it accepted it. The best level
    equals the one accepted stop that rests."""
    strategy = _trailing_exit("close > 99999")
    async with wire._restarted(seeded, _protected_long, strategy=strategy) as (paper, live):
        assert wire._agree(paper) is True
        await wire._settle(live, paper)
        wire._bar(live, "10000.0", 1)
        wire._bar(live, "10000.0", 2)
        await wire._settle(live, paper)
        posted, release = _hold_first_stop_post(live, refuse=refuse)
        try:
            wire._bar(live, "10050.0", 3)
            await wire._settle(live, paper)
            assert posted.is_set()
            [(qty, attempted)] = _stops_in(live, "SUBMITTED")
            assert qty == "1.000" and attempted > 9000.0, attempted
            [tp] = [o for o in live.kernel.cache.orders_open() if o.order_type.name == "LIMIT"]
            wire._close_fill(live, tp, qty="0.400", px="11000.0")
            await wire._settle(live, paper)
            positions = [str(p.quantity) for p in live.kernel.cache.positions_open()]
            held = _stops_in(live, "ACCEPTED")
        finally:
            release.set()
            await wire._settle(live, paper)
        accepted = _stops_in(live, "ACCEPTED")
        best = strategy._trailing_best_sl

    assert positions == ["0.600"], positions
    assert held == [("1.000", 9000.0)], held
    kept = 9000.0 if refuse else attempted
    assert accepted == [("0.600", kept)], accepted
    assert float(strategy.instrument.make_price(best)) == kept, best


async def test_pending_trail_does_not_send_while_close_is_open(
    seeded: dict[str, object],
) -> None:
    """B2: bars 3 and 4 both tighten before the live risk queue drains, so bar 4's level waits
    behind bar 3's unanswered POST. Bar 5 opens the reduce-only close; Binance then refuses
    bar 3's trail. The waiting level is dropped (the close owns the exit): the 9000 stop is
    never cancelled and no second trail goes out while the close is open."""
    strategy = _trailing_exit("close > 10250")
    async with wire._restarted(seeded, _protected_long, strategy=strategy) as (paper, live):
        assert wire._agree(paper) is True
        await wire._settle(live, paper)
        wire._bar(live, "10000.0", 1)
        wire._bar(live, "10000.0", 2)
        await wire._settle(live, paper)
        posted, release = _hold_first_stop_post(live, refuse=True)
        try:
            wire._bar(live, "10050.0", 3)
            wire._bar(live, "10150.0", 4)
            await wire._settle(live, paper)
            assert posted.is_set()
            assert len(_stops_in(live, "SUBMITTED")) == 1
            wire._bar(live, "10300.0", 5)
            await wire._settle(live, paper)
            [close] = [o for o in live.kernel.cache.orders_open() if o.order_type.name == "MARKET"]
            assert close.is_reduce_only
            before = live.transport.writes()
        finally:
            release.set()
            await wire._settle(live, paper)
        after = live.transport.writes()[len(before) :]
        accepted = _stops_in(live, "ACCEPTED")
        attempts = len(_stops_in(live, "REJECTED")) + len(_stops_in(live, "SUBMITTED"))
        best = strategy._trailing_best_sl

    assert accepted == [("1.000", 9000.0)], accepted
    assert attempts == 1, "only bar 3's trail reached the venue"
    assert after == [("POST", "/fapi/v1/algoOrder")], after  # bar 3's refused POST only
    assert best == 9000.0, best


def test_the_refused_replacement_is_logged_and_keeps_the_leg() -> None:
    """R1d's log line, pinned on the template itself: the strategy's ``self.log`` is NT's Rust
    logger (pytest cannot capture it inside the real node), so the text is asserted against a
    fake ``self``. A refused retry keeps its old stop, says which one and sends nothing more; an
    accepted replacement cancels the old leg, or itself once the position is gone."""
    from types import SimpleNamespace

    from nautilus_trader.model.data import Bar
    from nautilus_trader.model.enums import (
        OrderSide,
        OrderStatus,
        OrderType,
        PositionSide,
        TimeInForce,
    )
    from nautilus_trader.model.identifiers import ClientOrderId, InstrumentId
    from nautilus_trader.model.objects import Price, Quantity

    from vibe_quant.dsl.templates import ORDER_METHODS_LINES

    logged: list[str] = []

    class Log:
        def warning(self, msg: str, *_args: object) -> None:
            logged.append(msg)

    sent: list[str] = []

    class Recorder:
        def __call__(self, order: object, *_args: object) -> None:
            sent.append(str(getattr(order, "client_order_id", order)))

    iid = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")

    def leg(cid: str, ts: int, status: OrderStatus) -> SimpleNamespace:
        return SimpleNamespace(
            client_order_id=ClientOrderId(cid),
            is_closed=False,
            is_pending_cancel=False,
            is_reduce_only=True,
            leaves_qty=Quantity.from_str("1"),
            order_type=OrderType.STOP_MARKET,
            side=OrderSide.SELL,
            status=status,
            ts_init=ts,
            trigger_price=Price.from_str("9000.0"),
        )

    old = leg("O-OLD-STOP", 1, OrderStatus.ACCEPTED)
    new = leg("O-NEW-STOP", 2, OrderStatus.REJECTED)
    positions: list[object] = []
    cache = SimpleNamespace(
        order=lambda coid: new,
        orders_open=lambda **_kw: [o for o in (old, new) if o.status == OrderStatus.ACCEPTED],
        orders_inflight=lambda **_kw: [],
        positions_open=lambda **_kw: positions,
    )
    ns: dict[str, object] = {
        "Bar": Bar,
        "OrderStatus": OrderStatus,
        "Quantity": Quantity,
        "OrderSide": OrderSide,
        "OrderType": OrderType,
        "PositionSide": PositionSide,
        "TimeInForce": TimeInForce,
    }
    exec("\n".join(ORDER_METHODS_LINES), ns)  # noqa: S102
    fake = SimpleNamespace(
        log=Log(),
        cache=cache,
        id="S-1",
        instrument_id=iid,
        _replacing={ClientOrderId("O-NEW-STOP"): (OrderType.STOP_MARKET, False)},
        _swap_retry={OrderType.STOP_MARKET},  # this refusal is the retry's
        _swap_next={},
        _trailing_best_sl=9100.0,
        _entry_command_ok=lambda fn, args, price=None: True,
        cancel_order=Recorder(),
        submit_order=Recorder(),
        config=SimpleNamespace(command_release="", protection_post_first=True),
    )
    for name, fn in ns.items():
        if callable(fn) and name.startswith("_") and not hasattr(fake, name):
            setattr(fake, name, fn.__get__(fake))  # type: ignore[attr-defined]
    fake._settle_replacement(ClientOrderId("O-NEW-STOP"), accepted=False, reason="OrderRejected")

    [line] = logged
    assert "replacement" in line and "kept" in line, line
    assert "O-NEW-STOP" in line and "O-OLD-STOP" in line, line
    assert "OrderRejected" in line, line
    assert sent == [], "a refused retry cancels and sends nothing"
    assert fake._trailing_best_sl == 9000.0, "the trail rolls back to the stop that still rests"
    assert (fake._replacing, fake._swap_next, fake._swap_retry) == ({}, {}, set())

    # Teeth on the other branch: accepted with the long still open cancels the old leg ...
    new.status = OrderStatus.ACCEPTED
    positions.append(
        SimpleNamespace(
            instrument_id=iid, is_open=True, side=PositionSide.LONG, quantity=Quantity.from_str("1")
        )
    )
    fake._replacing[ClientOrderId("O-NEW-STOP")] = (OrderType.STOP_MARKET, False)
    fake._settle_replacement(ClientOrderId("O-NEW-STOP"), accepted=True)
    assert sent == ["O-OLD-STOP"], sent
    # ... and accepted after the position closed cancels the replacement itself.
    positions.clear()
    fake._replacing[ClientOrderId("O-NEW-STOP")] = (OrderType.STOP_MARKET, False)
    fake._settle_replacement(ClientOrderId("O-NEW-STOP"), accepted=True)
    assert sent == ["O-OLD-STOP", "O-NEW-STOP"], sent

    # R-5wa7l-2: a refused TRAIL replacement is not re-queued for the coalescing retry.
    sent.clear()
    new.status = OrderStatus.REJECTED
    fake._replacing[ClientOrderId("O-NEW-STOP")] = (OrderType.STOP_MARKET, True)
    fake._swap_retry.clear()
    fake._settle_replacement(ClientOrderId("O-NEW-STOP"), accepted=False, reason="OrderDenied")
    assert sent == [], "a refused trail sends nothing"
    assert fake._swap_next == {} and fake._swap_retry == set(), "no resize retry for a trail"
    assert fake._trailing_best_sl == 9000.0, "the trail still rolls back"


@pytest.mark.parametrize(
    ("long", "trigger", "close_out", "sent"),
    [
        (True, "9000.1", False, "9000.1"),  # tighter long trail goes
        (True, "9000.0", False, None),  # equal: nothing to move
        (True, "8999.9", False, None),  # looser than the resting stop: dropped
        (True, "9000.1", True, None),  # the exit close is out: dropped (B2)
        (False, "8999.9", False, "8999.9"),  # tighter short trail goes
        (False, "9000.0", False, None),
        (False, "9000.1", False, None),
    ],
)
def test_waiting_trail_goes_only_when_tighter_and_no_close_is_out(
    long: bool, trigger: str, close_out: bool, sent: str | None
) -> None:
    """INV-T at dispatch (``_advance_leg``), on the template itself: a waiting trail moves the
    stop only when it is strictly tighter than the resting stop @ 9000 and no reduce-only market
    close is out. Otherwise it keeps the resting trigger and, at an unchanged size, sends nothing."""
    from types import SimpleNamespace

    from nautilus_trader.model.data import Bar
    from nautilus_trader.model.enums import (
        OrderSide,
        OrderStatus,
        OrderType,
        PositionSide,
        TimeInForce,
    )
    from nautilus_trader.model.identifiers import ClientOrderId, InstrumentId
    from nautilus_trader.model.objects import Price, Quantity

    from vibe_quant.dsl.templates import ORDER_METHODS_LINES

    side = OrderSide.SELL if long else OrderSide.BUY
    qty = Quantity.from_str("1.000")

    def order(cid: str, kind: OrderType, px: str, status: OrderStatus) -> SimpleNamespace:
        return SimpleNamespace(
            client_order_id=ClientOrderId(cid),
            is_closed=False,
            is_pending_cancel=False,
            is_reduce_only=True,
            order_type=kind,
            side=side,
            status=status,
            ts_init=1,
            quantity=qty,
            leaves_qty=qty,
            trigger_price=Price.from_str(px),
        )

    rest = order("O-REST", OrderType.STOP_MARKET, "9000.0", OrderStatus.ACCEPTED)
    want = order("O-TRAIL", OrderType.STOP_MARKET, trigger, OrderStatus.INITIALIZED)
    close = order("O-CLOSE", OrderType.MARKET, "0", OrderStatus.SUBMITTED)
    iid = InstrumentId.from_str("BTCUSDT-PERP.BINANCE")
    pos = SimpleNamespace(
        instrument_id=iid,
        is_open=True,
        side=PositionSide.LONG if long else PositionSide.SHORT,
        quantity=qty,
    )
    submitted: list[object] = []
    ns: dict[str, object] = {
        "Bar": Bar,
        "OrderStatus": OrderStatus,
        "Quantity": Quantity,
        "OrderSide": OrderSide,
        "OrderType": OrderType,
        "PositionSide": PositionSide,
        "TimeInForce": TimeInForce,
    }
    exec("\n".join(ORDER_METHODS_LINES), ns)  # noqa: S102
    fake = SimpleNamespace(
        cache=SimpleNamespace(
            orders=lambda **_kw: [rest, close] if close_out else [rest],
            orders_open=lambda **_kw: [rest],
            orders_inflight=lambda **_kw: [],
            positions_open=lambda **_kw: [pos],
        ),
        id="S-1",
        instrument_id=iid,
        _replacing={},
        _swap_retry=set(),
        _swap_next={OrderType.STOP_MARKET: (want, True)},
        _entry_command_ok=lambda fn, args, price=None: True,
        submit_order=submitted.append,
        config=SimpleNamespace(command_release="", protection_post_first=True),
    )
    for name, fn in ns.items():
        if callable(fn) and name.startswith("_") and not hasattr(fake, name):
            setattr(fake, name, fn.__get__(fake))  # type: ignore[attr-defined]
    fake._advance_leg(OrderType.STOP_MARKET)

    assert [str(o.trigger_price) for o in submitted] == ([sent] if sent else []), submitted
    assert fake._swap_next == {}, "the waiting trail is consumed either way"


def _stops(live: _Live) -> list[tuple[str, str]]:
    """Unfinished STOP_MARKET legs as (qty, status), sorted."""
    return sorted(
        (str(o.quantity), o.status.name)
        for o in live.kernel.cache.orders()
        if o.order_type.name == "STOP_MARKET" and not o.is_closed
    )


def _targets(live: _Live) -> list[tuple[str, str]]:
    """Unfinished LIMIT legs as (qty, status), sorted."""
    return sorted(
        (str(o.quantity), o.status.name)
        for o in live.kernel.cache.orders()
        if o.order_type.name == "LIMIT" and not o.is_closed
    )


def _exiting_signal_level() -> Any:
    """``wire._exiting`` with signal_level stop and target (the P2 resize caller). Its adopted
    position keeps the 9000/11000 legs it finds on the venue (no snapshot needed to resize)."""
    from vibe_quant.dsl.compiler import StrategyCompiler
    from vibe_quant.dsl.parser import validate_strategy_dict

    dsl = validate_strategy_dict(
        {
            "name": "wire_level_probe",
            "timeframe": "1m",
            "indicators": {
                "sma_2": {"type": "SMA", "period": 2},
                "dc": {"type": "DONCHIAN", "period": 2},
            },
            "entry_conditions": {"long": ["sma_2 > 0"]},
            "exit_conditions": {"long": ["close > 10100"]},
            "stop_loss": {"type": "fixed_pct", "percent": 10.0},
            "take_profit": {"type": "fixed_pct", "percent": 10.0},
            "stop_loss_long": {"type": "signal_level", "indicator": "dc.lower"},
            "take_profit_long": {"type": "signal_level", "indicator": "dc.upper"},
        }
    )
    module = StrategyCompiler().compile_to_module(dsl)
    cfg = module.WireLevelProbeConfig.parse(
        json.dumps(
            {
                "instrument_id": "BTCUSDT-PERP.BINANCE",
                "order_id_tag": "000",
                "protection_post_first": True,
            }
        )
    )
    return module.WireLevelProbeStrategy(config=cfg)


def _second_close_fill(live: _Live, close: Any, qty: str) -> None:
    """Another piece of the same market close fills (``TradeId`` distinct from the first)."""
    from nautilus_trader.model.identifiers import TradeId
    from nautilus_trader.model.objects import Price, Quantity

    [position] = live.kernel.cache.positions_open()
    live.kernel.exec_engine.process(
        _stubs().order_filled(
            close,
            instrument=live.kernel.cache.instrument(live.iid),
            account_id=wire._ACCOUNT,
            venue_order_id=close.venue_order_id,
            position_id=position.id,
            trade_id=TradeId("second-market-close-fill"),
            last_qty=Quantity.from_str(qty),
            last_px=Price.from_str("10200.0"),
        )
    )


def _gate(live: _Live, verb: str, path: str, *, first_only: bool = True) -> dict[str, Any]:
    """Hold the venue's answer to the first ``verb path`` request (``first_only``) or every one
    until ``release`` is set; record every stop POST and the most unfinished stops ever seen
    when a conditional-order write leaves (the "never more than 2 legs of a kind" bar)."""
    import asyncio
    from urllib.parse import urlparse

    state: dict[str, Any] = {
        "started": asyncio.Event(),
        "release": asyncio.Event(),
        "posts": 0,
        "peak": 0,
    }
    fake = live.transport.request
    held = {"n": 0}

    async def request(method: object, url: str, **kwargs: object) -> object:
        where = urlparse(url).path
        if where == "/fapi/v1/algoOrder" and not str(method).endswith("GET"):
            state["peak"] = max(state["peak"], len(_stops(live)))
            if str(method).endswith("POST"):
                state["posts"] += 1
        if str(method).endswith(verb) and where == path and (held["n"] == 0 or not first_only):
            held["n"] += 1
            state["started"].set()
            await state["release"].wait()
        return await fake(method, url, **kwargs)

    live.transport.request = request  # type: ignore[method-assign,assignment]
    return state


@pytest.mark.parametrize(
    "strategy", [wire._exiting, _exiting_signal_level], ids=["market", "signal_level"]
)
async def test_two_partial_fills_before_stop_ack_converge_to_one_stop(
    seeded: dict[str, object], strategy: Any
) -> None:
    """B1 (reviewer probe, board #9351): the close fills 0.400 then 0.200 while the first stop
    replacement's answer is still out. The second fill sends nothing for the stop (one swap per
    leg kind in flight); once the 0.600 is accepted and the 1.000 cancelled, ONE 0.400 goes out.
    Steady state: exactly one accepted 0.400 stop and target; never more than two stops."""
    import asyncio

    async with wire._restarted(seeded, _protected_long, strategy=strategy()) as (paper, live):
        close = await _partial_exit(live, paper)
        gate = _gate(live, "POST", "/fapi/v1/algoOrder")
        wire._close_fill(live, close, qty="0.400", px="10200.0")
        await live.drain()
        await asyncio.wait_for(gate["started"].wait(), 1)
        _second_close_fill(live, close, "0.200")
        await live.drain()
        before_ack = (_stops(live), gate["posts"])
        gate["release"].set()
        for _ in range(4):
            await live.drain()
        [position] = live.kernel.cache.positions_open()
        final = (str(position.quantity), _stops(live), _targets(live))

    assert before_ack == ([("0.600", "SUBMITTED"), ("1.000", "ACCEPTED")], 1), before_ack
    assert final == ("0.400", [("0.400", "ACCEPTED")], [("0.400", "ACCEPTED")]), final
    assert gate["posts"] == 2 and gate["peak"] <= 2, gate


async def test_late_cancel_ack_holds_the_next_stop_until_the_old_one_is_gone(
    seeded: dict[str, object],
) -> None:
    """B1, answers out of order: the 0.600 stop is accepted but Binance answers the 1.000's
    DELETE only after the second fill (and after both target swaps finished). No third stop is
    POSTed while the 1.000 is still being cancelled; its OrderCanceled sends the 0.400."""
    import asyncio

    async with wire._restarted(seeded, _protected_long, strategy=wire._exiting()) as (paper, live):
        close = await _partial_exit(live, paper)
        gate = _gate(live, "DELETE", "/fapi/v1/algoOrder")
        wire._close_fill(live, close, qty="0.400", px="10200.0")
        await live.drain()
        await asyncio.wait_for(gate["started"].wait(), 1)
        _second_close_fill(live, close, "0.200")
        for _ in range(3):
            await live.drain()
        before_ack = (_stops(live), _targets(live), gate["posts"])
        gate["release"].set()
        for _ in range(4):
            await live.drain()
        final = (_stops(live), _targets(live))

    assert before_ack == (
        [("0.600", "ACCEPTED"), ("1.000", "PENDING_CANCEL")],
        [("0.400", "ACCEPTED")],
        1,
    ), before_ack
    assert final == ([("0.400", "ACCEPTED")], [("0.400", "ACCEPTED")]), final
    assert gate["posts"] == 2 and gate["peak"] <= 2, gate


async def test_hold_after_the_second_fill_keeps_a_covering_stop(
    seeded: dict[str, object],
) -> None:
    """B1 under a hold: the venue holds after the second fill, while the first replacement's
    answer is out. The 0.600 is accepted, every later write is refused at the wire. INV: the
    0.400 position keeps an accepted reduce-only stop of at least its size, and no more than two
    stops exist."""
    import asyncio

    async with wire._restarted(seeded, _protected_long, strategy=wire._exiting()) as (paper, live):
        close = await _partial_exit(live, paper)
        gate = _gate(live, "POST", "/fapi/v1/algoOrder")
        wire._close_fill(live, close, qty="0.400", px="10200.0")
        await live.drain()
        await asyncio.wait_for(gate["started"].wait(), 1)
        _second_close_fill(live, close, "0.200")
        await live.drain()
        paper._latch(wire.H, kind="test")
        gate["release"].set()
        for _ in range(4):
            await live.drain()
        [position] = live.kernel.cache.positions_open()
        qty = str(position.quantity)
        stops = _stops(live)

    assert qty == "0.400"
    assert any(state == "ACCEPTED" and float(q) >= 0.400 for q, state in stops), stops
    assert len(stops) <= 2 and gate["peak"] <= 2, (stops, gate)


# ---------------------------------------------------------------------------------------------
# T3 (P8, P9, P11, P12, P13): the operator/halt/shutdown exits keep the protective legs while
# the position is open, and the guard cleans up a STOPPED strategy's legs once the coin is flat.
# ---------------------------------------------------------------------------------------------


def _stopped_with_resting_protection() -> Any:
    """``wire._compiled`` already stopped, its SL/TP still resting on the venue (P12: a strategy
    stopped before its legs went; its ``on_stop`` sends nothing)."""
    compiled = wire._compiled()

    class StoppedWithRestingProtection(type(compiled)):  # type: ignore[misc]
        def on_stop(self) -> None:
            pass

    return StoppedWithRestingProtection(config=compiled.config)


@pytest.mark.parametrize("exit_path", ["close_all", "halt", "stopped_close_all", "shutdown"])
async def test_operator_close_all_preserves_stop_if_hold_latches(
    seeded: dict[str, object], exit_path: str
) -> None:
    """R6/R7/R8/R9 (reviewer probe B4, copied): the venue holds after the FIRST write of an
    operator close-all / halt / a stopped strategy's flatten / the SIGTERM ``on_stop``. Every one
    of them sends the reduce-only close first and keeps the stop and target ACCEPTED: the
    position is never left without its stop. Before, each path cancelled both legs first and an
    accepted stop DELETE stranded the position."""
    from vibe_quant.paper.guard import HaltReason

    strategy = _stopped_with_resting_protection() if exit_path == "stopped_close_all" else None
    async with wire._restarted(seeded, _protected_long, strategy=strategy) as (paper, live):
        assert wire._agree(paper) is True
        await wire._settle(live, paper)
        writes, positions, stops, _limits = _outcome(live)
        assert (writes, positions, stops) == (
            [],
            ["1.000"],
            [("1.000", "ACCEPTED")],
        ), (writes, positions, stops)
        live.verified = True
        armed = _latch_after_nth_write(live, paper, 1)  # 1 = the close's POST
        armed["on"] = True
        if exit_path == "stopped_close_all":
            live.strategy.stop()
            assert paper._guard.close_all().errors == []
        elif exit_path == "close_all":
            assert paper._guard.close_all().errors == []
        elif exit_path == "halt":
            assert paper._guard.halt(HaltReason.MANUAL, "operator halt")
        else:
            live.strategy.stop()
        await wire._settle(live, paper)
        writes, positions, stops, _limits = _outcome(live)
        targets = _targets(live)
        held = paper._venue_hold()
        closed = live.strategy.is_stopped

    assert held is not None, "the venue latched the hold"
    assert writes == [("POST", "/fapi/v1/order")], writes
    assert positions == ["1.000"], positions
    assert stops == [("1.000", "ACCEPTED")], stops
    assert targets == [("1.000", "ACCEPTED")], targets
    if exit_path == "halt":
        # R7: the halt flattens now and stops the strategy only once the coin is flat
        # (``_stop_exited_strategies`` never runs under the hold).
        assert not closed, "a halted strategy is not stopped while its position is open"


def _closes(live: _Live) -> list[Any]:
    """Every reduce-only MARKET order the session sent (the exit closes)."""
    return [
        o for o in live.kernel.cache.orders() if o.is_reduce_only and o.order_type.name == "MARKET"
    ]


async def test_close_all_cancels_legs_after_flat(seeded: dict[str, object]) -> None:
    """R6b: a healthy close-all sends the reduce-only close alone while the position is open;
    once the close fills, NT's exit loop sees no open position or order and finalizes
    (``is_exiting()`` False). The PositionClosed cleanup then cancels both legs by id: the
    legs end CANCELED, the target included, on a flat book."""
    async with wire._restarted(seeded, _protected_long) as (paper, live):
        assert wire._agree(paper) is True
        await wire._settle(live, paper)
        live.verified = True
        start = len(live.transport.writes())
        assert paper._guard.close_all().errors == []
        await wire._settle(live, paper)
        before_fill = live.transport.writes()[start:]
        [close] = _closes(live)
        live.venue = wire._healthy_venue(live)  # the fill answers like a healthy venue
        wire._close_fill(live, close)
        await wire._settle(live, paper)
        for _ in range(3):
            if not live.strategy.is_exiting():
                break
            live.strategy._check_market_exit(None)  # type: ignore[attr-defined]
            await wire._settle(live, paper)
        exiting = live.strategy.is_exiting()
        writes = live.transport.writes()[start:]
        positions = [str(p.quantity) for p in live.kernel.cache.positions_open()]
        stops = _stops(live)
        targets = _targets(live)

    assert before_fill == [("POST", "/fapi/v1/order")], before_fill
    assert exiting is False, "the exit loop finalized once the coin was flat"
    assert positions == [], positions
    assert ("DELETE", "/fapi/v1/algoOrder") in writes, writes
    assert ("DELETE", "/fapi/v1/order") in writes, writes
    assert stops == [], stops
    assert targets == [], targets


async def test_stopped_strategy_legs_cancelled_after_flat(
    seeded: dict[str, object],
) -> None:
    """R8b: the operator closes a STOPPED strategy's position with a healthy fill. It gets no
    events of its own, so the GUARD (which does) cancels one DELETE per own leg by id on the
    PositionClosed: both legs end CANCELED on a flat coin, never resting there."""
    strategy = _stopped_with_resting_protection()
    async with wire._restarted(seeded, _protected_long, strategy=strategy) as (paper, live):
        assert wire._agree(paper) is True
        await wire._settle(live, paper)
        live.verified = True
        stop_id = str(_stops_ids(live)["STOP_MARKET"])
        target_id = str(_stops_ids(live)["LIMIT"])
        live.strategy.stop()
        await wire._settle(live, paper)
        start = len(live.transport.writes())
        seen: list[tuple[str, str]] = []
        _watch_cancels(live, seen)
        assert paper._guard.close_all().errors == []
        await wire._settle(live, paper)
        [close] = _closes(live)
        # R8b teeth: the flatten itself sends the close alone, both legs still resting -- the
        # guard's cleanup, not a cancel-first flatten, is what removes them.
        at_flatten = (list(seen), _stops(live), _targets(live))
        live.venue = wire._healthy_venue(live)
        wire._close_fill(live, close)
        await wire._settle(live, paper)
        positions = [str(p.quantity) for p in live.kernel.cache.positions_open()]
        stops = _stops(live)
        targets = _targets(live)
        writes = live.transport.writes()[start:]

    assert at_flatten == ([], [("1.000", "ACCEPTED")], [("1.000", "ACCEPTED")]), at_flatten
    assert positions == [], positions
    assert stops == [] and targets == [], (stops, targets)
    assert sorted(seen) == sorted(
        [("/fapi/v1/algoOrder", stop_id), ("/fapi/v1/order", target_id)]
    ), seen
    assert ("POST", "/fapi/v1/order") in writes, writes


def _stops_ids(live: _Live) -> dict[str, Any]:
    """The client order id of the one resting STOP_MARKET and the one resting LIMIT."""
    legs: dict[str, Any] = {}
    for order in live.kernel.cache.orders():
        if order.is_reduce_only and order.order_type.name in ("STOP_MARKET", "LIMIT"):
            legs[order.order_type.name] = order.client_order_id
    return legs


def _watch_cancels(live: _Live, seen: list[tuple[str, str]]) -> None:
    """Record ``(path, client id)`` of every DELETE that reaches the transport from now on."""
    from urllib.parse import parse_qs, urlparse

    fake = live.transport.request

    async def request(method: object, url: str, **kwargs: object) -> object:
        if str(method).endswith("DELETE"):
            query = parse_qs(urlparse(url).query)
            ids = query.get("origClientOrderId") or query.get("clientAlgoId") or ["(none)"]
            seen.append((urlparse(url).path, ids[0]))
        return await fake(method, url, **kwargs)

    live.transport.request = request  # type: ignore[method-assign,assignment]


async def test_shutdown_logs_the_legs_it_leaves_on_binance() -> None:
    """R9/Q1=A, pinned on the template itself: ``on_stop`` names every reduce-only leg that may
    still rest (the next start cancels them), open position or flat (B2), a pending cancel
    marked unresolved. NT's ``self.log`` is the Rust logger, so the text is asserted against a
    fake ``self``; no leg left says nothing, and the outbox path (backtests) still sends nothing
    and says nothing."""
    from types import SimpleNamespace

    from nautilus_trader.model.enums import OrderType
    from nautilus_trader.model.identifiers import ClientOrderId
    from nautilus_trader.model.objects import Quantity

    from vibe_quant.dsl.templates import ON_STOP_LINES

    logged: list[str] = []

    class Log:
        def warning(self, msg: str) -> None:
            logged.append(msg)

    def leg(cid: str, kind: OrderType, qty: str, pending: bool = False) -> SimpleNamespace:
        return SimpleNamespace(
            client_order_id=ClientOrderId(cid),
            order_type=kind,
            quantity=Quantity.from_str(qty),
            is_pending_cancel=pending,
        )

    legs = [
        leg("O-STOP-1", OrderType.STOP_MARKET, "1.000"),
        leg("O-TARGET-1", OrderType.LIMIT, "1.000"),
    ]
    asked: list[bool] = []

    def protective(include_pending: bool = False) -> list[SimpleNamespace]:
        asked.append(include_pending)
        return list(legs)

    calls: list[str] = []
    fake = SimpleNamespace(
        log=Log(),
        instrument_id="BTCUSDT-PERP.BINANCE",
        _position_open=True,
        _protective_orders=protective,
        _sizing_skips={},
        config=SimpleNamespace(command_release="", protection_post_first=True),
        close_all_positions=lambda iid: calls.append(f"close:{iid}"),
        cancel_all_orders=lambda iid: calls.append(f"cancel:{iid}"),
    )
    ns: dict[str, object] = {}
    exec("\n".join(ON_STOP_LINES), ns)  # noqa: S102
    for fn in ns.values():
        if callable(fn) and getattr(fn, "__name__", "").startswith(("on_stop", "_warn_left")):
            setattr(fake, fn.__name__, fn.__get__(fake))

    fake.on_stop()
    assert calls == ["close:BTCUSDT-PERP.BINANCE", "cancel:BTCUSDT-PERP.BINANCE"]

    [line] = logged
    assert asked == [True], "the warning's selection includes pending cancels"
    assert "O-STOP-1" in line and "O-TARGET-1" in line, line
    assert "position still open" in line, line
    assert "reduce-only" in line and "next start" in line, line
    assert "STOP_MARKET 1.000" in line and "LIMIT 1.000" in line, line
    assert "cancel unresolved" not in line, line

    # B2: flat, one leg's cancel still pending -- both named, that one marked unresolved.
    logged.clear()
    fake._position_open = False
    legs[0] = leg("O-STOP-1", OrderType.STOP_MARKET, "1.000", pending=True)
    fake.on_stop()
    [line] = logged
    assert "flat" in line, line
    assert "O-STOP-1 (STOP_MARKET 1.000, cancel unresolved)" in line, line
    assert "O-TARGET-1 (LIMIT 1.000)" in line, line

    # No leg left behind: no warning at all.
    logged.clear()
    legs.clear()
    fake.on_stop()
    assert logged == []
    legs.append(leg("O-STOP-1", OrderType.STOP_MARKET, "1.000"))

    # Backtests (outbox) still send nothing and say nothing.
    fake._position_open = True
    fake.config.command_release = "bar"
    calls.clear()
    fake.on_stop()
    assert (calls, logged) == ([], [])


async def test_cancel_all_with_position_cancels_entries_only(
    seeded: dict[str, object],
) -> None:
    """R12: with the position open and a resting NON-reduce-only entry next to the two legs, the
    strategy's ``cancel_all_orders`` sends exactly one DELETE (the entry's own id) and leaves the
    stop and target resting. Flat, the same call cancels both legs by id (R10, unchanged)."""
    from nautilus_trader.model.enums import OrderSide, TimeInForce
    from nautilus_trader.model.objects import Price, Quantity

    async with wire._restarted(seeded, _protected_long) as (paper, live):
        assert wire._agree(paper) is True
        await wire._settle(live, paper)
        entry = live.accepted(
            live.strategy.order_factory.limit(
                live.iid,
                OrderSide.BUY,
                Quantity.from_str("0.500"),
                price=Price.from_str("9500.0"),
                time_in_force=TimeInForce.GTC,
            )
        )
        seen: list[tuple[str, str]] = []
        _watch_cancels(live, seen)
        live.strategy.cancel_all_orders(live.iid, order_side=OrderSide.NO_ORDER_SIDE)
        await wire._settle(live, paper)
        stops, targets = _stops(live), _targets(live)
        held = seen
        _ = entry

    assert [cid for _path, cid in held] == [str(entry.client_order_id)], held
    assert stops == [("1.000", "ACCEPTED")], stops
    assert targets == [("1.000", "ACCEPTED")], targets


@pytest.mark.parametrize("held", [False, True], ids=["retry", "retry-held"])
async def test_close_all_retries_once_a_venue_rejects_the_close(
    seeded: dict[str, object], held: bool
) -> None:
    """B3 (reviewer probe, adapted): Binance rejects the first close of a healthy Close All. NT's
    exit timer retries a residual position only with an EMPTY order book, which the retained
    SL/TP never give; the generated strategy's own ``_check_market_exit`` re-sends the close
    while only protective legs work (bounded by NT's attempt count): 2 POSTs, flat, legs
    cleaned up, exit finalized. The venue holding right after the rejection: the retry reaches
    the wire gate and is refused there -- still 1 POST, the position open with both legs
    resting. (The reviewer's cancel-first control no longer applies: the wire gate keeps
    reduce-only legs while the position is open, B1.)"""
    from urllib.parse import urlparse

    import msgspec
    from nautilus_trader.common.component import TimeEvent
    from nautilus_trader.core.uuid import UUID4
    from nautilus_trader.model.enums import OrderStatus

    compiled = wire._compiled()
    strategy = type(compiled)(
        config=msgspec.structs.replace(
            compiled.config,
            market_exit_max_attempts=8,
        )
    )
    async with wire._restarted(seeded, _protected_long, strategy=strategy) as (paper, live):
        assert wire._agree(paper)
        await wire._settle(live, paper)
        live.verified = True
        wire._healthy_venue(live)
        start = len(live.transport.writes())
        wrapped = live.transport.request
        rejected = False

        async def reject_first_close(method: object, url: str, **kwargs: object) -> object:
            nonlocal rejected
            if (
                not rejected
                and str(method).endswith("POST")
                and urlparse(url).path == "/fapi/v1/order"
            ):
                rejected = True
                out = await type(live.transport).request(live.transport, method, url, **kwargs)
                if held:
                    paper._latch(wire.H, kind="test")
                return out
            return await wrapped(method, url, **kwargs)

        live.transport.request = reject_first_close  # type: ignore[method-assign,assignment]
        assert paper._guard.close_all().errors == []
        await wire._settle(live, paper)
        assert _closes(live)[0].status == OrderStatus.REJECTED
        t = live.kernel.clock.timestamp_ns()
        tick = TimeEvent("T3-MarketExit", UUID4(), t, t)
        for _ in range(live.strategy.config.market_exit_max_attempts):
            if not live.strategy.is_exiting():
                break
            live.strategy._check_market_exit(tick)  # type: ignore[attr-defined]
            await wire._settle(live, paper)
        posts = live.transport.writes()[start:].count(("POST", "/fapi/v1/order"))
        positions = [str(p.quantity) for p in live.kernel.cache.positions_open()]
        legs = (_stops(live), _targets(live))
        exiting = live.strategy.is_exiting()

    if held:
        assert (posts, positions) == (1, ["1.000"]), (posts, positions)
        assert legs == ([("1.000", "ACCEPTED")], [("1.000", "ACCEPTED")]), legs
    else:
        assert (posts, positions) == (2, []), (posts, positions, legs)
        assert legs == ([], []), legs
        assert exiting is False, "the exit finalized once the legs were gone"


@pytest.mark.parametrize("position_open", [True, False], ids=["pending-cancel", "already-flat"])
async def test_stop_warns_about_legs_left_on_a_held_wire(
    seeded: dict[str, object], position_open: bool
) -> None:
    """B2 (reviewer probe, copied): SIGTERM under a hold. Open position with the stop's cancel
    pending (the gate refuses it, NT restores ACCEPTED), or an already-flat coin whose two legs
    still rest: the warning names EVERY leg that may still rest on Binance, both cases. The real
    strategy's order calls and cache; only its logger is a recorder (the Rust harness filters
    WARN)."""
    from types import SimpleNamespace

    from nautilus_trader.model.enums import OrderStatus

    from vibe_quant.dsl.templates import ON_STOP_LINES

    async def already_flat(live: _Live) -> None:
        wire._accept_cancels(live)
        live.sl_tp()

    async with wire._restarted(seeded, _protected_long if position_open else already_flat) as (
        paper,
        live,
    ):
        await wire._settle(live, paper)
        if position_open:
            assert wire._agree(paper)
            await wire._settle(live, paper)
        legs = [o for o in live.kernel.cache.orders_open() if o.is_reduce_only]
        stop = next(o for o in legs if o.order_type.name == "STOP_MARKET")
        start = len(live.transport.writes())
        if position_open:
            live.strategy.cancel_order(stop)
            assert stop.status == OrderStatus.PENDING_CANCEL
        paper._latch(wire.H, kind="test")
        messages: list[str] = []
        functions: dict[str, Any] = {}
        exec("\n".join(ON_STOP_LINES), functions)  # noqa: S102
        observer = SimpleNamespace(
            log=SimpleNamespace(warning=messages.append),
            instrument_id=live.iid,
            _position_open=live.strategy._position_open,
            _protective_orders=live.strategy._protective_orders,
            config=live.strategy.config,
            close_all_positions=live.strategy.close_all_positions,
            cancel_all_orders=live.strategy.cancel_all_orders,
        )
        observer._warn_left_protection = lambda: functions["_warn_left_protection"](observer)
        functions["on_stop"](observer)
        await wire._settle(live, paper)
        writes = live.transport.writes()[start:]
        status = stop.status

    assert writes == [], writes
    assert status == OrderStatus.ACCEPTED
    [line] = messages
    assert all(str(leg.client_order_id) in line for leg in legs), (legs, line)
    assert "cancel unresolved" in line, line


async def test_open_cancel_all_respects_side_filter(seeded: dict[str, object]) -> None:
    """S1 (reviewer probe, copied): with the position open, ``cancel_all_orders(order_side=BUY)``
    cancels only the BUY entry (NT's side filter), never the SELL one, nor the legs."""
    from nautilus_trader.model.enums import OrderSide, OrderStatus
    from nautilus_trader.model.objects import Price, Quantity

    async with wire._restarted(seeded, _protected_long) as (paper, live):
        assert wire._agree(paper)
        await wire._settle(live, paper)
        entries = {
            side: live.accepted(
                live.strategy.order_factory.limit(
                    live.iid, side, Quantity.from_str("0.500"), Price.from_str(price)
                )
            )
            for side, price in ((OrderSide.BUY, "9500.0"), (OrderSide.SELL, "11500.0"))
        }
        seen = wire._cancel_ids(live)
        live.strategy.cancel_all_orders(live.iid, order_side=OrderSide.BUY)
        await wire._settle(live, paper)
        legs = (_stops(live), _targets(live))
        sell = entries[OrderSide.SELL].status

    assert seen == [("/fapi/v1/order", str(entries[OrderSide.BUY].client_order_id))], seen
    assert sell == OrderStatus.ACCEPTED
    # _targets lists every LIMIT: the reduce-only 1.000 target and the SELL 0.500 entry
    assert legs == ([("1.000", "ACCEPTED")], [("0.500", "ACCEPTED"), ("1.000", "ACCEPTED")]), legs


# --------------------------------------------------------------------------- risk review findings
# (risk-5wa7l-2): which leg survives when two rest, one close per retry, a failing warning.


def _hold_after_stop_delete(live: _Live) -> None:
    """The wire holds right after a conditional-order DELETE left: nothing can repair it."""
    from urllib.parse import urlparse

    fake = live.transport.request

    async def request(method: object, url: str, **kwargs: object) -> object:
        out = await fake(method, url, **kwargs)
        if str(method).endswith("DELETE") and urlparse(url).path == "/fapi/v1/algoOrder":
            live.held = wire.H
        return out

    live.transport.request = request  # type: ignore[method-assign,assignment]


def _fill_part(live: _Live, order: Any, qty: str, trade: str, *, opens: bool = False) -> None:
    from nautilus_trader.model.identifiers import TradeId
    from nautilus_trader.model.objects import Price, Quantity

    kernel = live.kernel
    [*open_positions] = kernel.cache.positions_open()
    kernel.exec_engine.process(
        _stubs().order_filled(
            order,
            instrument=kernel.cache.instrument(live.iid),
            account_id=wire._ACCOUNT,
            venue_order_id=order.venue_order_id,
            trade_id=TradeId(trade),
            position_id=None if opens else open_positions[0].id,
            last_qty=Quantity.from_str(qty),
            last_px=Price.from_str("10000.0"),
        )
    )


def _accepted_market(live: _Live, side: str, qty: str, *, reduce_only: bool) -> Any:
    from nautilus_trader.model.enums import OrderSide
    from nautilus_trader.model.objects import Quantity

    return live.accepted(
        live.strategy.order_factory.market(
            live.iid, OrderSide[side], Quantity.from_str(qty), reduce_only=reduce_only
        )
    )


def _open_quantities(live: _Live) -> list[str]:
    return [str(p.quantity) for p in live.kernel.cache.positions_open()]


async def test_a_late_smaller_stop_never_replaces_the_one_that_covers() -> None:
    """Long 1.000 shrinks to 0.600, and grows back to 1.000 before Binance answers the 0.600
    stop: the resting 1.000 stop is the one to keep, even if the wire holds right after."""
    async with wire._live(strategy=wire._compiled()) as live:
        wire._healthy_venue(live, fill=False)
        wire._accept_cancels(live)
        entry = _accepted_market(live, "BUY", "1.400", reduce_only=False)
        _fill_part(live, entry, "1.000", "open", opens=True)
        await live.drain()
        assert _stops(live) == [("1.000", "ACCEPTED")]
        _hold_after_stop_delete(live)
        gate = _gate(live, "POST", "/fapi/v1/algoOrder")

        close = _accepted_market(live, "SELL", "0.400", reduce_only=True)
        _fill_part(live, close, "0.400", "shrink")
        await live.drain()
        assert gate["started"].is_set()  # the 0.600 stop is out, unanswered
        _fill_part(live, entry, "0.400", "regrow")
        await live.drain()
        gate["release"].set()
        await live.drain()

        assert _open_quantities(live) == ["1.000"]
        assert _stops(live) == [("1.000", "ACCEPTED")]


async def test_an_unanswered_repair_never_displaces_the_accepted_stop() -> None:
    """The restart repair's full-size stop is still unanswered when a partial close makes the
    small resting stop sufficient; Binance then refuses the repair. The small stop stays."""
    from decimal import Decimal

    from nautilus_trader.model.enums import OrderSide
    from nautilus_trader.model.objects import Price, Quantity

    from vibe_quant.paper.protection import RepairMemo, repair

    async def adopted(live: _Live) -> None:
        await wire._long(live)
        factory = live.strategy.order_factory
        live.accepted(
            factory.stop_market(
                live.iid, OrderSide.SELL, Quantity.from_str("0.400"),
                trigger_price=Price.from_str("9000.0"), reduce_only=True,
            )
        )  # fmt: skip
        live.accepted(
            factory.limit(
                live.iid, OrderSide.SELL, Quantity.from_str("1.000"),
                price=Price.from_str("11000.0"), reduce_only=True,
            )
        )  # fmt: skip

    async with wire._live(strategy=wire._compiled(), before_start=adopted, verified=False) as live:
        await live.drain()
        live.verified = True
        wire._accept_cancels(live)  # every POST is refused by the default transport
        _hold_after_stop_delete(live)
        gate = _gate(live, "POST", "/fapi/v1/algoOrder")
        repair(live.strategy, owned=Decimal("1.000"), memo=RepairMemo())
        await live.drain()
        assert gate["started"].is_set()
        close = _accepted_market(live, "SELL", "0.600", reduce_only=True)
        _fill_part(live, close, "0.600", "partial-close")
        await live.drain()
        gate["release"].set()
        await live.drain()

        assert _open_quantities(live) == ["0.400"]
        assert _stops(live) == [("0.400", "ACCEPTED")]


async def test_one_exit_retry_sends_one_close() -> None:
    """No protective leg rests, so NT's own exit check re-sends the close; ours must not add a
    second one in the same tick."""
    from nautilus_trader.common.component import TimeEvent
    from nautilus_trader.core.uuid import UUID4

    compiled = wire._compiled()

    class NoProtection(type(compiled)):  # type: ignore[misc]
        def _submit_sl_tp_orders(self, *args: object, **kwargs: object) -> None:
            pass

    strategy = NoProtection(config=compiled.config)
    async with wire._live(guard=True, strategy=strategy, before_start=wire._long) as live:
        assert _stops(live) == []
        assert live.guard.close_all().errors == []
        await live.drain()
        before = len(_closes(live))
        now = live.kernel.clock.timestamp_ns()
        live.strategy._check_market_exit(TimeEvent("exit-check", UUID4(), now, now))

        assert len(_closes(live)) == before + 1


async def test_a_failing_shutdown_warning_does_not_stop_the_shutdown() -> None:
    """Listing the legs left behind is only a warning: if it fails, the strategy still stops
    (raised, NT would never reach the disconnect)."""
    compiled = wire._compiled()

    class BrokenListing(type(compiled)):  # type: ignore[misc]
        def _protective_orders(self, include_pending: bool = False) -> list[Any]:
            if include_pending:
                raise OSError("cache unavailable")
            return list(super()._protective_orders())

    strategy = BrokenListing(config=compiled.config)
    async with wire._live(strategy=strategy, before_start=_protected_long) as live:
        live.strategy.stop()
        await live.drain()

        assert live.strategy.is_stopped
        assert len(_closes(live)) == 1
