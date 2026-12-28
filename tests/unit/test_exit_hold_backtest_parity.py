"""R14/R14b backtest parity pins for the protective-order rewrite (design arch-5wa7l-1).

A thin-bar partial close (resize), an ATR trail that ratchets then stops out, and a plain
stop-out run on the real ``BacktestEngine`` harness in all three backtest modes. Their
reduce-only order series and open positions are pinned to the literals captured on main
``9b9bc8db``, so a fill, status, price or trigger drift shows up here.
"""

from __future__ import annotations

from typing import Any

import pytest
from nautilus_trader.model.data import Bar, TradeTick
from nautilus_trader.model.objects import Price, Quantity

from tests.unit import test_position_mode_reverse as replay
from tests.unit.test_position_mode_reverse import _dispose_engines  # noqa: F401 (autouse fixture)

# Harness ``Row`` fields: (type, status, qty, px, ts_last, trigger), plain sorted.
Pin = tuple[str, str, float, float, int, float]
_PX = Price.from_str("10301.0")
_THIN = Quantity.from_str("0.004")
_TICK = Quantity.from_str("0.001")
_RISE = [10000.0, 10000.0, 10050.0, 10300.0, 10350.0, 10400.0]


def _dsl(name: str, **over: Any) -> dict[str, Any]:
    return replay.dsl(
        name, position_mode=None, entry_conditions={"long": ["close between 9999 10001"]}, **over
    )


# Captured on main 9b9bc8db: fixture -> (dsl, closes, immediate pins, outbox pins). Positions are
# flat in every case, and the bar and tick outbox modes give the same series.
CASES: dict[str, tuple[dict[str, Any], list[float], list[Pin], list[Pin]]] = {
    "partial_close": (
        _dsl("t0_partial_close", exit_conditions={"long": ["close > 10100"]}),
        [10000.0, 10000.0, 10000.0, 10300.0, 9700.0, 9700.0, 9700.0],
        [
            ("LIMIT", "CANCELED", 0.0, 10400.0, 1199999000000, 0.0),
            ("LIMIT", "CANCELED", 0.0, 10400.0, 1499999000000, 0.0),
            ("MARKET", "CANCELED", 0.001, 10301.0, 1199999000000, 0.0),
            ("STOP_MARKET", "CANCELED", 0.0, 0.0, 1199999000000, 9800.0),
            ("STOP_MARKET", "FILLED", 0.499, 9700.0, 1499999000000, 9800.0),
        ],
        [
            ("LIMIT", "CANCELED", 0.0, 10400.0, 1319999000000, 0.0),
            ("LIMIT", "REJECTED", 0.0, 10400.0, 1319999000000, 0.0),
            ("MARKET", "CANCELED", 0.001, 10301.0, 1259999000000, 0.0),
            ("STOP_MARKET", "FILLED", 0.499, 9700.0, 1319999000000, 9800.0),
            ("STOP_MARKET", "REJECTED", 0.0, 0.0, 1319999000000, 9800.0),
        ],
    ),
    "atr_trail": (
        _dsl(
            "t0_atr_trail",
            indicators={"atr": {"type": "ATR", "period": 3}},
            exit_conditions={},
            stop_loss={"type": "atr_trailing", "atr_multiplier": 2.0, "indicator": "atr"},
            take_profit={"type": "fixed_pct", "percent": 10.0},
        ),
        [10000.0] * 3 + _RISE + [9800.0] * 2,
        [
            ("LIMIT", "CANCELED", 0.0, 11000.0, 2999999000000, 0.0),
            ("STOP_MARKET", "CANCELED", 0.0, 0.0, 2099999000000, 10016.7),
            ("STOP_MARKET", "CANCELED", 0.0, 0.0, 2399999000000, 10111.1),
            ("STOP_MARKET", "CANCELED", 0.0, 0.0, 2699999000000, 10190.7),
            ("STOP_MARKET", "FILLED", 0.5, 9800.0, 2999999000000, 10260.5),
            ("STOP_MARKET", "REJECTED", 0.0, 0.0, 899999000000, 10000.0),
        ],
        [
            ("LIMIT", "CANCELED", 0.0, 11000.0, 2819999000000, 0.0),
            ("STOP_MARKET", "CANCELED", 0.0, 0.0, 2159999000000, 10016.7),
            ("STOP_MARKET", "CANCELED", 0.0, 0.0, 2459999000000, 10111.1),
            ("STOP_MARKET", "FILLED", 0.5, 9800.0, 2759999000000, 10190.7),
            ("STOP_MARKET", "REJECTED", 0.0, 0.0, 1019999000000, 10000.0),
            ("STOP_MARKET", "REJECTED", 0.0, 0.0, 2759999000000, 10260.5),
        ],
    ),
    "stop_out": (
        _dsl("t0_stop_out", exit_conditions={}),
        [10000.0, 10000.0, 10000.0, 9000.0, 9000.0, 9000.0],
        [
            ("LIMIT", "CANCELED", 0.0, 10400.0, 1199999000000, 0.0),
            ("STOP_MARKET", "FILLED", 0.5, 9000.0, 1199999000000, 9800.0),
        ],
        [
            ("LIMIT", "CANCELED", 0.0, 10400.0, 1019999000000, 0.0),
            ("STOP_MARKET", "FILLED", 0.5, 9000.0, 959999000000, 9800.0),
        ],
    ),
}


def _patch_thin(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    """Thin data where the exit fills, so the partial close never fills as one order."""
    real_bars, real_ticks = replay._bars, replay._fill_ticks

    def bars(closes: list[float], tf: str) -> list[Bar]:
        result = real_bars(closes, tf)
        if (mode == "immediate" and tf == "5m") or tf == "1m":
            i = 3 if mode == "immediate" else 20
            b = result[i]
            result[i] = Bar(b.bar_type, _PX, _PX, _PX, _PX, _THIN, b.ts_event, b.ts_init)
        return result

    def ticks(closes: list[float]) -> list[TradeTick]:
        return [
            TradeTick(
                t.instrument_id, _PX, _TICK, t.aggressor_side, t.trade_id, t.ts_event, t.ts_init
            )
            if t.ts_init == replay.tick_ts(3)
            else t
            for t in real_ticks(closes)
        ]

    monkeypatch.setattr(replay, "_bars", bars)
    monkeypatch.setattr(replay, "_fill_ticks", ticks)


def _assert_pins(fixture: str, mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    dsl, closes, immediate, outbox = CASES[fixture]
    if fixture == "partial_close":
        _patch_thin(monkeypatch, mode)
    out = replay.run(closes, d=dsl, mode=mode)
    rows = sorted(
        (o.type, o.status, o.qty, o.px, o.ts, o.trigger) for o in out.orders if o.reduce_only
    )
    assert (rows, out.open_positions) == (immediate if mode == "immediate" else outbox, [])


@pytest.mark.parametrize("fixture", list(CASES))
def test_immediate_mode_fills_unchanged(fixture: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """R14: immediate mode keeps main's reduce-only orders and open positions."""
    _assert_pins(fixture, "immediate", monkeypatch)


@pytest.mark.parametrize("fixture", list(CASES))
@pytest.mark.parametrize("mode", ["bar", "tick"])
def test_outbox_modes_fills_unchanged(
    fixture: str, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R14b: the bar and tick outbox modes keep main's pins for the same fixtures."""
    _assert_pins(fixture, mode, monkeypatch)


def test_backtest_resize_cancels_the_old_stop_first_under_venue_latency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ruling R-5wa7l-1 (reviewer probe, board #9358): every backtest keeps cancel-then-submit.
    A default-built strategy has ``protection_post_first`` off. With a 60 ms venue latency a thin
    bar partially closes 0.001 of 0.500; the 0.499 replacement must take the later stop-out and
    the 0.500 stop be cancelled -- exactly the cancel-first order of base ``880eb536``. Forcing
    the paper switch on in the same backtest moves the stop-out to the old 0.500 stop instead
    (teeth: the default is what keeps the fills)."""
    import json

    from nautilus_trader.backtest.models import LatencyModel

    dsl = _dsl("review_latency_resize", exit_conditions={"long": ["close between 10199 10201"]})
    closes = [10000.0, 10000.0, 10000.0, 10200.0, 10301.0, 10300.0, 9700.0, 9700.0]
    real_bars = replay._bars

    def thin(closes: list[float], tf: str) -> list[Bar]:
        result = real_bars(closes, tf)
        b = result[4]
        result[4] = Bar(b.bar_type, b.open, b.high, b.low, b.close, _THIN, b.ts_event, b.ts_init)
        return result

    monkeypatch.setattr(replay, "_bars", thin)

    def stops(**cfg: Any) -> list[tuple[str, str, list[tuple[str, str, int]]]]:
        latency = LatencyModel(base_latency_nanos=60_000_000)
        out = replay.run(closes, d=dsl, mode="immediate", latency=latency, **cfg)
        return sorted(
            (
                str(order.events[0].quantity),
                order.status.name,
                [
                    (str(event.last_qty), str(event.last_px), event.ts_event)
                    for event in order.events
                    if type(event).__name__ == "OrderFilled"
                ],
            )
            for order in out.engine.cache.orders()
            if order.order_type.name == "STOP_MARKET"
        )

    _strategy_cls, config_cls = replay.compile_dsl(dsl)
    assert (
        config_cls.parse(json.dumps({"instrument_id": replay.IID})).protection_post_first is False
    )
    assert stops() == [
        ("0.499", "FILLED", [("0.499", "9700.0", replay.bar_ts(6))]),
        ("0.500", "CANCELED", []),
    ]
    assert stops(protection_post_first=True) == [
        ("0.499", "CANCELED", []),
        ("0.500", "FILLED", [("0.499", "9700.0", replay.bar_ts(6))]),
    ]


def test_backtest_trail_ignores_the_close_guard_under_venue_latency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B3 / R-5wa7l-1 (reviewer probe, board #9386): the trail's close guard is paper/live only.
    A 60 ms venue latency, bar 6 signals the close and tightens the trail on the same bar, thin
    bar 7 fills 0.001 of the close. Every backtest keeps base ``880eb536``'s one reduce-only fill;
    a guard here added a 0.499 STOP_MARKET fill at 9800.0 on bar 11."""
    from nautilus_trader.backtest.models import LatencyModel

    dsl = _dsl(
        "review_latency_trail_exit",
        indicators={"atr": {"type": "ATR", "period": 3}},
        exit_conditions={"long": ["close between 10499 10501"]},
        stop_loss={"type": "atr_trailing", "atr_multiplier": 2.0, "indicator": "atr"},
        take_profit={"type": "fixed_pct", "percent": 20.0},
    )
    closes = [10000.0, 10000.0, 10000.0, 10050.0, 10300.0, 10350.0, 10500.0]
    closes += [10450.0, 10240.0, 10240.0, 10240.0, 9800.0, 9800.0]
    real_bars = replay._bars

    def thin(closes: list[float], tf: str) -> list[Bar]:
        result = real_bars(closes, tf)
        b = result[7]
        result[7] = Bar(b.bar_type, b.open, b.high, b.low, b.close, _THIN, b.ts_event, b.ts_init)
        return result

    monkeypatch.setattr(replay, "_bars", thin)
    out = replay.run(
        closes, d=dsl, mode="immediate", latency=LatencyModel(base_latency_nanos=60_000_000)
    )
    fills = [(o.type, o.qty, o.px, o.ts, o.trigger) for o in out.orders if o.reduce_only and o.qty]
    assert fills == [("MARKET", 0.001, 10450.0, 2399999000000, 0.0)], fills
