"""Stream harness: drive a COMPILED strategy's real ``_feed_pta_buffer`` path.

``run_stream`` pushes bar events through the generated ``_feed_pta_buffer`` /
``_update_pta_indicators`` (buffer append, 25%-slack trim, per-bar recompute)
without an NT engine and records the ``_pta_values`` snapshot after every bar,
so a test can compare indicator value streams (memo on vs off) across buffer
trims.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from vibe_quant.dsl.compiler import StrategyCompiler
from vibe_quant.dsl.indicators import indicator_registry, pta_buffer_cap, pta_lookback
from vibe_quant.dsl.parser import validate_strategy_dict
from vibe_quant.dsl.prefix_memo import MEMO, refresh_enabled
from vibe_quant.dsl.pta_buffer import PtaBuffer

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from vibe_quant.dsl.pta_replay import PtaPrecomputed
    from vibe_quant.dsl.schema import StrategyDSL

# (timeframe, open, high, low, close, volume)
BarEvent = tuple[str, float, float, float, float, float]


def bits(a: np.ndarray) -> np.ndarray:
    """float64 values as uint64 bit patterns."""
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


def schedule(n: int, cap: int, lookback: int, prefill: int = 0) -> Iterator[tuple[int, int]]:
    """Yield the buffer window after each bar: grow to cap+cap//4+1, cut to last cap.

    ``prefill`` starts the stream at the steady state -- a buffer already holding
    ``prefill`` rows, exactly as right after a trim -- instead of from an empty
    one; the two ``prefill=0`` parametrizations keep the empty-start growth
    (window 12 -> cap) covered.
    """
    start = 0
    if prefill:  # steady state: a buffer already holding ``prefill`` rows
        yield start, prefill
    for end in range(prefill + 1, n + 1):
        if end - start > cap + cap // 4:
            start = end - cap
        if end - start >= lookback:
            yield start, end


def ohlcv_from_bars(bars: Sequence[BarEvent]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": [b[1] for b in bars],
            "high": [b[2] for b in bars],
            "low": [b[3] for b in bars],
            "close": [b[4] for b in bars],
            "volume": [b[5] for b in bars],
        }
    )


def _strategy_dict(
    indicators: dict[str, dict[str, Any]],
    timeframe: str,
    additional_timeframes: list[str] | None,
) -> StrategyDSL:
    """The minimal validated strategy that declares exactly ``indicators``."""
    names = list(indicators)
    return validate_strategy_dict(
        {
            "name": "pta_stream",
            "timeframe": timeframe,
            "indicators": indicators,
            "additional_timeframes": additional_timeframes or [],
            "entry_conditions": {"long": [f"{names[0]} > 0"]},
            "exit_conditions": {"long": [f"{names[0]} < 0"]},
            "stop_loss": {"type": "fixed_pct", "percent": 2.0},
            "take_profit": {"type": "fixed_pct", "percent": 4.0},
        }
    )


def compile_source(
    indicators: dict[str, dict[str, Any]],
    timeframe: str = "1h",
) -> str:
    """Generated source for a strategy whose only content is ``indicators``."""
    return StrategyCompiler().compile(_strategy_dict(indicators, timeframe, None))


def compile_indicators(
    indicators: dict[str, dict[str, Any]],
    timeframe: str = "1h",
    additional_timeframes: list[str] | None = None,
) -> tuple[ModuleType, type]:
    """Compile a strategy whose only content is ``indicators`` (a raw DSL dict)."""
    dsl = _strategy_dict(indicators, timeframe, additional_timeframes)
    module = StrategyCompiler().compile_to_module(dsl)
    cls = next(v for k, v in vars(module).items() if k.endswith("Strategy") and k != "Strategy")
    return module, cls


@contextmanager
def memo_env(enabled: bool) -> Iterator[None]:
    """Set the kill switch and start from an empty global memo."""
    old = os.environ.get("VIBE_QUANT_PTA_MEMO")
    os.environ["VIBE_QUANT_PTA_MEMO"] = "1" if enabled else "0"
    refresh_enabled()
    MEMO.clear()
    try:
        yield
    finally:
        if old is None:
            del os.environ["VIBE_QUANT_PTA_MEMO"]
        else:
            os.environ["VIBE_QUANT_PTA_MEMO"] = old
        refresh_enabled()


def stream_buffer_caps(
    specs: dict[str, tuple[str, dict[str, object], str]],
) -> dict[str, int]:
    """Per-timeframe buffer cap ``run_stream`` gives the harness strategy.

    Mirrors the generated ``__init__``: a timeframe is unbounded (cap 0) when any indicator on
    it has ``requires_full_history``, otherwise ``pta_buffer_cap`` of its lookbacks.
    """
    lookback = {name: pta_lookback(t, params) for name, (t, params, _) in specs.items()}
    full = {
        tf: any(
            spec is not None and spec.requires_full_history
            for spec in (indicator_registry.get(t) for t, _, ftf in specs.values() if ftf == tf)
        )
        for tf in {tf for _, _, tf in specs.values()}
    }
    return {
        tf: pta_buffer_cap(
            [lookback[n] for n, (_, _, t) in specs.items() if t == tf], full_history=full[tf]
        )
        for tf in sorted(full)
    }


def run_stream(
    compiled_cls: type,
    bars: Sequence[BarEvent],
    memo: bool,
    *,
    specs: dict[str, tuple[str, dict[str, object], str]],
    precompute: dict[str, PtaPrecomputed] | None = None,
) -> list[dict[str, float]]:
    """Feed ``bars`` and return the ``_pta_values`` snapshot after each event.

    ``specs``: indicator name -> (registry type, params, timeframe), mirroring
    what the generated ``__init__`` derives from the config. ``precompute``
    installs ``_pta_pre`` (the runner's seam); each bar then carries ``ts_init``
    = its index within its timeframe. ``None`` leaves the strategy on the live
    per-bar path.
    """
    harness: Any = type("Harness", (compiled_cls,), {"config": SimpleNamespace(instrument_id="X")})
    inst: Any = harness.__new__(harness)
    tfs = sorted({tf for _, _, tf in specs.values()})
    inst._pta_values = {}
    inst._pta_params = {name: params for name, (_, params, _) in specs.items()}
    inst._pta_lookback = {name: pta_lookback(t, params) for name, (t, params, _) in specs.items()}
    inst._pta_buffer_cap = stream_buffer_caps(specs)
    inst._pta_bufs = {tf: PtaBuffer(inst._pta_buffer_cap[tf]) for tf in tfs}
    if precompute is not None:
        inst._pta_pre = precompute
    seen = dict.fromkeys(tfs, 0)
    out: list[dict[str, float]] = []
    with memo_env(memo):
        for tf, o, h, lo, c, v in bars:
            bar = SimpleNamespace(open=o, high=h, low=lo, close=c, volume=v, ts_init=seen[tf])
            seen[tf] += 1
            inst._feed_pta_buffer(tf, bar)
            out.append(dict(inst._pta_values))
    return out


def random_walk_bars(n: int, seed: int = 7, tf: str = "1h") -> list[BarEvent]:
    rng = np.random.RandomState(seed)
    close = 100.0 + np.cumsum(rng.randn(n) * 0.5)
    high = close + np.abs(rng.randn(n)) * 0.4
    low = close - np.abs(rng.randn(n)) * 0.4
    return [
        (tf, float(close[i]), float(high[i]), float(low[i]), float(close[i]), 1.0) for i in range(n)
    ]
