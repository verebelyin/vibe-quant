"""Gate stages must fail the run loudly on DataUnavailableError.

Missing bars / missing aux data for a gate-only window is a run-level data
problem, not a candidate quality signal: it must propagate out of run()
instead of being swallowed as a rejection reason.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from tests.unit.test_discovery_pipeline import _mock_backtest
from vibe_quant.discovery.pipeline import DiscoveryConfig, DiscoveryPipeline
from vibe_quant.errors import MissingBarDataError

if TYPE_CHECKING:
    from vibe_quant.discovery.operators import StrategyChromosome


def _missing_bars(_chrom: StrategyChromosome) -> dict[str, Any]:
    raise MissingBarDataError(
        "No catalog bars for BTCUSDT-1h-LAST-EXTERNAL in window 2024-03-16..2024-06-01"
    )


def _factory(fn: Any) -> Any:
    """backtest_fn_factory that ignores the window and returns fn."""

    def factory(_start: str, _end: str) -> Any:
        return fn

    return factory


def _config(**overrides: Any) -> DiscoveryConfig:
    defaults: dict[str, Any] = {
        "population_size": 6,
        "max_generations": 2,
        "elite_count": 1,
        "top_k": 2,
        "min_trades": 50,
        "symbols": ["BTC/USDT"],
        "timeframe": "1h",
        "start_date": "2024-01-01",
        "end_date": "2024-03-16",
        "train_test_split": 0.5,
        "holdout_start_date": "2024-03-16",
        "holdout_end_date": "2024-06-01",
        "require_dsr": False,
        "max_workers": 1,
    }
    defaults.update(overrides)
    return DiscoveryConfig(**defaults)


class TestWFAGateDataErrors:
    def test_wfa_missing_bar_data_fails_the_run(self) -> None:
        pipe = DiscoveryPipeline(
            _config(wfa_oos_step_days=30, wfa_min_consistency=0.5),
            _mock_backtest,
            holdout_backtest_fn=_mock_backtest,
            backtest_fn_factory=_factory(_missing_bars),
        )
        with pytest.raises(MissingBarDataError):
            pipe.run()
