"""Shared helpers for the fast-tier parity and as-of test files."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from vibe_quant.dsl.compiler import StrategyCompiler
from vibe_quant.dsl.indicators import pta_lookback
from vibe_quant.dsl.parser import validate_strategy_dict
from vibe_quant.dsl.pta_buffer import PtaBuffer
from vibe_quant.dsl.pta_replay import asof_context_columns
from vibe_quant.fast_tier.signals import Signals

if TYPE_CHECKING:
    import pytest
    from nautilus_trader.model.data import Bar

MIN = 60_000_000_000
METRICS = ("total_trades", "total_return", "sharpe_ratio", "profit_factor", "max_drawdown")


def instrument_id(symbol: str) -> str:
    return f"{symbol}-PERP.BINANCE"


def bar_type(symbol: str) -> str:
    return f"{instrument_id(symbol)}-1-MINUTE-LAST-EXTERNAL"


def wired_strategy(
    indicators: dict[str, dict[str, Any]],
    *,
    instrument_id: str,
    entry: str,
    exit_: str,
    cap: int,
) -> Any:
    """A generated 1m strategy whose ``_pta_*`` state mirrors what its ``__init__`` builds."""
    dsl = validate_strategy_dict(
        {
            "name": "asof_probe",
            "timeframe": "1m",
            "indicators": indicators,
            "entry_conditions": {"long": [entry]},
            "exit_conditions": {"long": [exit_]},
            "stop_loss": {"type": "fixed_pct", "percent": 0.8},
            "take_profit": {"type": "fixed_pct", "percent": 1.0},
        }
    )
    module = StrategyCompiler().compile_to_module(dsl)
    cls = next(v for k, v in vars(module).items() if k.endswith("Strategy") and k != "Strategy")
    config_cls = getattr(module, cls.__name__.removesuffix("Strategy") + "Config")
    harness = type("Wired", (cls,), {"config": config_cls(instrument_id=instrument_id)})
    inst: Any = harness.__new__(harness)
    params = {
        name: {k: v for k, v in cfg.items() if k != "type"} for name, cfg in indicators.items()
    }
    inst._pta_values = {}
    inst._prev_values = {}
    inst._last_close = 0.0
    inst._pta_params = params
    inst._pta_lookback = {
        name: pta_lookback(cfg["type"], params[name]) for name, cfg in indicators.items()
    }
    inst._pta_buffer_cap = {"1m": cap}
    inst._pta_bufs = {"1m": PtaBuffer(cap, with_close_ns=True)}
    inst._pta_step_ns = {"1m": MIN}
    return inst


def frame(bars: list[Bar]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            c: [float(getattr(b, c)) for b in bars]
            for c in ("open", "high", "low", "close", "volume")
        }
    )


def ts_init(bars: list[Bar]) -> np.ndarray:
    return np.fromiter((int(b.ts_init) for b in bars), dtype=np.int64, count=len(bars))


def bits(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=np.float64).view(np.int64)


def asof_column(
    symbol: str,
    indicator: str,
    params: dict[str, object],
    frame: pd.DataFrame,
    close: np.ndarray,
) -> tuple[np.ndarray, int]:
    """The as-of column of ``indicator`` over ``frame`` and its first written row."""
    [(key, column, first)] = asof_context_columns(
        {"ind": params},
        {"ind": (indicator, "1m")},
        "1m",
        frame,
        close,
        instrument_id(symbol),
    )
    assert key == "ind"
    assert frame.attrs == {}, "the shared frame must not be mutated"
    return column, first


def feed_reference(strategy: Any, bars: list[Bar], key: str = "ind") -> tuple[Signals, np.ndarray]:
    """One pass of ``compute_signals``' loop with the values the generated feed writes."""
    n = len(bars)
    ready = np.zeros(n, dtype=bool)
    le = np.zeros(n, dtype=bool)
    se = np.zeros(n, dtype=bool)
    lx = np.zeros(n, dtype=bool)
    sx = np.zeros(n, dtype=bool)
    fed = np.empty(n, dtype=np.float64)
    checks = [
        getattr(strategy, name, None)
        for name in (
            "_check_long_entry",
            "_check_short_entry",
            "_check_long_exit",
            "_check_short_exit",
        )
    ]
    for i, bar in enumerate(bars):
        strategy._feed_pta_buffer("1m", bar)
        fed[i] = strategy._pta_values[key]
        strategy._last_close = float(bar.close)
        if not strategy._indicators_ready():
            continue
        ready[i] = True
        for out, check in zip((le, se, lx, sx), checks, strict=True):
            if check is not None:
                out[i] = check(bar)
        strategy._update_prev_values(bar)
    return Signals(ready, le, se, lx, sx), fed


def fills(positions: list[Any]) -> list[tuple[Any, ...]]:
    return [
        (
            int(f.ts_event),
            f.order_side.name,
            f.order_type.name,
            str(f.last_qty),
            str(f.last_px),
            str(f.commission),
        )
        for pos in sorted(positions, key=lambda p: int(p.ts_opened))
        for f in pos.events
    ]


def genome(indicator: str, params: dict[str, float], threshold: float) -> Any:
    from vibe_quant.discovery.operators import (
        ConditionType,
        Direction,
        StrategyChromosome,
        StrategyGene,
    )

    return StrategyChromosome(
        entry_genes=[StrategyGene(indicator, params, ConditionType.GT, threshold)],
        exit_genes=[StrategyGene("WILLR", {"period": 14.0}, ConditionType.GT, -20.0)],
        stop_loss_pct=0.8,
        take_profit_pct=1.0,
        direction=Direction.LONG,
    )


def capture_nt_positions(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Any]]:
    """Spy on NTScreeningRunner._extract_metrics; returns the dict it stores positions in."""
    from vibe_quant.screening import nt_runner
    from vibe_quant.validation.extraction import all_positions

    captured: dict[str, list[Any]] = {}
    original = nt_runner.NTScreeningRunner._extract_metrics

    def grab(self: Any, params: Any, bt_result: Any, engine: Any, *a: Any, **k: Any) -> Any:
        captured["positions"] = all_positions(engine)
        return original(self, params, bt_result, engine, *a, **k)

    monkeypatch.setattr(nt_runner.NTScreeningRunner, "_extract_metrics", grab)
    return captured
