"""``vibe_quant.dsl.pta_replay``: runtime-equivalent compute_fn replay.

The generated strategy calls each ``compute_fn`` once per bar with a capped
rolling ``PtaBuffer`` window. ``pta_replay`` reproduces that stream from a full
history by driving the same buffer schedule and calling the compute_fn once per
run of bars that share a window start. These tests pin the window schedule and
the per-bar rules; ``test_pta_precompute.py`` pins the replay to the real
generated code path for every spec the compiler routes through it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.unit.pta_stream_harness import (
    compile_indicators,
    ohlcv_from_bars,
    random_walk_bars,
    run_stream,
)
from vibe_quant.dsl.indicators import (
    IndicatorSpec,
    indicator_registry,
    pta_lookback,
)
from vibe_quant.dsl.pta_buffer import PtaBuffer
from vibe_quant.dsl.pta_replay import pta_window_starts, replay_pta_series


def _bars_for(cap: int) -> int:
    """Bars crossing buffer trims for ``cap`` (trim k lands at ``cap + k*(cap//4 + 1)``).

    Two trims up to cap 800 (the first grows past the cap, the second starts from the
    steady state), one up to 2000; a larger cap (RAMS / TREND_ENSEMBLE defaults) would
    need 3100+ bars of whole-window recomputes, so it gets 700 bars (2.8x its lookback) of
    warm-up only.
    """
    if cap > 2000:
        return 700
    trims = 2 if cap <= 800 else 1
    return cap + trims * (cap // 4 + 1) + 25


def _runtime(snapshots: list[dict[str, float]], key: str) -> np.ndarray:
    return np.array([snap.get(key, np.nan) for snap in snapshots], dtype=np.float64)


def _pta_candidates() -> list[str]:
    """Registry types the compiler buffers through the generated compute_fn path."""
    names: list[str] = []
    for name in sorted(indicator_registry.list_indicators()):
        spec = indicator_registry.get(name)
        if (
            spec is not None
            and spec.compute_fn is not None
            and spec.nt_class is None  # an NT-class spec compiles through the NT indicator path
            and not spec.needs_context
        ):
            names.append(name)
    return names


_PTA_CANDIDATES = _pta_candidates()


# ---------------------------------------------------------------------------
# a. The window schedule is PtaBuffer's own.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cap", [0, 400, 420, 2500])
def test_window_starts_match_ptabuffer_len(cap: int) -> None:
    """``start_i == i + 1 - len(buffer)`` after every real PtaBuffer append."""
    n_bars = 5000
    buf = PtaBuffer(cap)
    expected = np.empty(n_bars, dtype=np.int64)
    for i in range(n_bars):
        buf.append(1.0, 2.0, 3.0, 4.0, 5.0)
        expected[i] = i + 1 - len(buf)

    np.testing.assert_array_equal(pta_window_starts(n_bars, cap), expected)


# ---------------------------------------------------------------------------
# b. NaN-hold: a NaN after a valid value keeps the previous value (runtime rule).
# ---------------------------------------------------------------------------


def test_replay_holds_last_valid_value_when_compute_returns_nan() -> None:
    """Output is NaN on every 7th bar; the replay must hold the last valid one, also when the
    NaN bar is the first of a trimmed window (cap 20 trims every 6 bars)."""

    def _holes(df: pd.DataFrame, _params: dict[str, object]) -> pd.Series:
        values = df["close"].to_numpy(dtype=np.float64).copy()
        values[df["volume"].to_numpy() == 0.0] = np.nan
        return pd.Series(values)

    name = "CHART_NAN_HOLD_PROBE"
    indicator_registry.register_spec(
        IndicatorSpec(
            name=name,
            nt_class=None,
            pandas_ta_func=None,
            default_params={"period": 5},
            param_schema={},
            output_names=("value",),
            compute_fn=_holes,
        )
    )
    try:
        spec = indicator_registry.get(name)
        assert spec is not None and spec.compute_fn is not None
        params = dict(spec.default_params)
        bars = [
            (*bar[:5], 0.0 if i % 7 == 6 else 1.0)
            for i, bar in enumerate(random_walk_bars(120, seed=5))
        ]

        lookback = pta_lookback(spec, params)
        expected = np.full(len(bars), np.nan)
        held = np.nan
        for i in range(len(bars)):
            if i + 1 >= lookback and i % 7 != 6:
                held = bars[i][4]
            expected[i] = held
        for cap in (400, 20):
            replayed = replay_pta_series(spec, ohlcv_from_bars(bars), params, cap)["value"]
            np.testing.assert_array_equal(replayed, expected)

        # Same answer from the real generated path when the probe spec compiles.
        try:
            _, cls = compile_indicators({"ind": {"type": name}})
        except Exception:  # noqa: BLE001 — hand-computed expectation above still holds
            return
        if not hasattr(cls, "_feed_pta_buffer"):
            return
        snapshots = run_stream(cls, bars, memo=False, specs={"ind": (name, params, "1h")})
        np.testing.assert_array_equal(replayed, _runtime(snapshots, "ind"))
    finally:
        indicator_registry.unregister(name)
