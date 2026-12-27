"""Tests for fitness evaluation module."""

from __future__ import annotations

from typing import Any

import pytest

from vibe_quant.discovery.fitness import (
    COMPLEXITY_PENALTY_CAP,
    MIN_TRADES,
    MIN_TRADES_1M,
    SL_TP_RATIO_PENALTY_CAP,
    FitnessResult,
    compute_complexity_penalty,
    compute_overtrade_penalty,
    compute_sl_tp_penalty,
    evaluate_population,
    pareto_rank,
)
from vibe_quant.discovery.operators import (
    ConditionType,
    Direction,
    StrategyChromosome,
    StrategyGene,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_gene(indicator: str = "RSI", period: int = 14) -> StrategyGene:
    return StrategyGene(
        indicator_type=indicator,
        parameters={"period": float(period)},
        condition=ConditionType.CROSSES_ABOVE,
        threshold=30.0,
    )


def _make_chromosome(n_entry: int = 1, n_exit: int = 1) -> StrategyChromosome:
    return StrategyChromosome(
        entry_genes=[_make_gene() for _ in range(n_entry)],
        exit_genes=[_make_gene() for _ in range(n_exit)],
        stop_loss_pct=0.05,
        take_profit_pct=0.10,
        direction=Direction.LONG,
    )


def _make_result(
    sharpe: float = 1.5,
    max_dd: float = 0.2,
    pf: float = 1.8,
    trades: int = 100,
    penalty: float = 0.0,
    raw: float = 0.5,
    adjusted: float = 0.5,
    passed: bool = True,
    filters: dict[str, bool] | None = None,
) -> FitnessResult:
    return FitnessResult(
        sharpe_ratio=sharpe,
        max_drawdown=max_dd,
        profit_factor=pf,
        total_trades=trades,
        total_return=0.1,
        complexity_penalty=penalty,
        overtrade_penalty=0.0,
        sl_tp_penalty=0.0,
        raw_score=raw,
        adjusted_score=adjusted,
        passed_filters=passed,
        filter_results=filters or {},
    )


# =============================================================================
# compute_complexity_penalty
# =============================================================================


class TestComplexityPenalty:
    def test_no_penalty_below_threshold(self) -> None:
        assert compute_complexity_penalty(1) == 0.0
        assert compute_complexity_penalty(0) == 0.0

    def test_penalty_five_genes(self) -> None:
        # (5-2) * 0.02 = 0.06
        assert compute_complexity_penalty(5) == pytest.approx(0.06)

    def test_penalty_capped(self) -> None:
        # (10-2) * 0.02 = 0.16 -> capped at 0.1
        assert compute_complexity_penalty(10) == pytest.approx(COMPLEXITY_PENALTY_CAP)


# =============================================================================
# Overtrade penalty (timeframe-scaled)
# =============================================================================


class TestOvertradePenalty:
    """compute_overtrade_penalty scales threshold by timeframe.

    Healthy 1m strategies emit thousands of trades; gating those at the
    4h-calibrated 300 threshold zeroed out every adjusted_score in prod.

    regression: vibe-quant-pbgl
    """

    def test_scales_by_timeframe(self) -> None:
        # 2000 trades is healthy on 5m (threshold 1000) but excessive on 4h (300).
        # 4h: excess=1700, penalty=0.05 * 17 → capped at 0.3
        # 5m: excess=1000, penalty=0.05 * 10 = 0.5 → capped at 0.3
        # So both hit the cap; use smaller counts to show divergence.
        # At 700 trades: 4h hits 0.05 * 4 = 0.2; 5m under threshold → 0.0.
        assert compute_overtrade_penalty(700, "4h") == pytest.approx(0.20)
        assert compute_overtrade_penalty(700, "5m") == 0.0
        # 15m (threshold 500): 700 → excess 200 → 0.10
        assert compute_overtrade_penalty(700, "15m") == pytest.approx(0.10)
        # 1m (threshold 3000): 2000 trades is below → 0.0
        assert compute_overtrade_penalty(2000, "1m") == 0.0

    def test_unknown_timeframe_falls_back_to_default(self) -> None:
        # Unknown timeframes use the global 4h-calibrated threshold.
        assert compute_overtrade_penalty(500, "7m") == pytest.approx(0.10)
        assert compute_overtrade_penalty(500, None) == pytest.approx(0.10)

    def test_penalty_capped_at_0_3(self) -> None:
        # Massive trade count hits the 0.3 cap regardless of timeframe.
        assert compute_overtrade_penalty(100000, "4h") == pytest.approx(0.3)
        assert compute_overtrade_penalty(100000, "1m") == pytest.approx(0.3)


# =============================================================================
# Minimum trade filter (tested via evaluate_population)
# =============================================================================


class TestMinTradeFilter:
    def test_below_minimum_gets_zero_score(self) -> None:
        chrom = _make_chromosome()

        def bt_fn(_: StrategyChromosome) -> dict[str, Any]:
            return {
                "sharpe_ratio": 3.0,
                "max_drawdown": 0.1,
                "profit_factor": 3.0,
                "total_trades": MIN_TRADES - 1,
            }

        results = evaluate_population([chrom], bt_fn)
        assert results[0].adjusted_score == 0.0
        # raw_score should still be computed
        assert results[0].raw_score > 0.0

    def test_at_minimum_gets_nonzero(self) -> None:
        chrom = _make_chromosome()

        def bt_fn(_: StrategyChromosome) -> dict[str, Any]:
            return {
                "sharpe_ratio": 2.0,
                "max_drawdown": 0.2,
                "profit_factor": 2.0,
                "total_trades": MIN_TRADES,
                "total_return": 0.05,
            }

        results = evaluate_population([chrom], bt_fn)
        assert results[0].adjusted_score > 0.0

    def test_negative_return_gets_zero_score(self) -> None:
        """High Sharpe but negative return → zero fitness (GA efficiency gate)."""
        chrom = _make_chromosome()

        def bt_fn(_: StrategyChromosome) -> dict[str, Any]:
            return {
                "sharpe_ratio": 3.84,
                "max_drawdown": 0.044,
                "profit_factor": 2.05,
                "total_trades": 111,
                "total_return": -0.044,
            }

        results = evaluate_population([chrom], bt_fn)
        assert results[0].adjusted_score == 0.0
        assert results[0].raw_score > 0.0

    def test_zero_return_gets_zero_score(self) -> None:
        """Exactly zero return → zero fitness."""
        chrom = _make_chromosome()

        def bt_fn(_: StrategyChromosome) -> dict[str, Any]:
            return {
                "sharpe_ratio": 2.0,
                "max_drawdown": 0.1,
                "profit_factor": 1.5,
                "total_trades": MIN_TRADES,
                "total_return": 0.0,
            }

        results = evaluate_population([chrom], bt_fn)
        assert results[0].adjusted_score == 0.0

    def test_custom_min_trades_gate(self) -> None:
        """min_trades parameter controls the trade count hard gate."""
        chrom = _make_chromosome()

        def bt_fn(_: StrategyChromosome) -> dict[str, Any]:
            return {
                "sharpe_ratio": 3.0,
                "max_drawdown": 0.1,
                "profit_factor": 3.0,
                "total_trades": 80,
                "total_return": 0.10,
            }

        # Default min_trades=50: passes (80 >= 50)
        results_default = evaluate_population([chrom], bt_fn)
        assert results_default[0].adjusted_score > 0.0

        # Explicit min_trades=100: fails (80 < 100)
        results_strict = evaluate_population([chrom], bt_fn, min_trades=100)
        assert results_strict[0].adjusted_score == 0.0


# =============================================================================
# Pareto ranking
# =============================================================================


class TestParetoRank:
    def test_clear_fronts(self) -> None:
        # best dominates mid, mid dominates worst
        best = _make_result(sharpe=3.0, max_dd=0.1, pf=3.0)
        mid = _make_result(sharpe=2.0, max_dd=0.2, pf=2.0)
        worst = _make_result(sharpe=1.0, max_dd=0.3, pf=1.0)
        ranks = pareto_rank([worst, best, mid])
        # best=idx1 -> rank 0, mid=idx2 -> rank 1, worst=idx0 -> rank 2
        assert ranks[0] == 2  # worst
        assert ranks[1] == 0  # best
        assert ranks[2] == 1  # mid


# =============================================================================
# evaluate_population
# =============================================================================


class TestEvaluatePopulation:
    def test_basic_evaluation(self) -> None:
        chrom = _make_chromosome(n_entry=2, n_exit=1)  # 3 genes

        def bt_fn(_: StrategyChromosome) -> dict[str, Any]:
            return {
                "sharpe_ratio": 2.0,
                "max_drawdown": 0.2,
                "profit_factor": 2.5,
                "total_trades": 100,
                "total_return": 0.5,
            }

        results = evaluate_population([chrom], bt_fn)
        assert len(results) == 1
        r = results[0]
        assert r.sharpe_ratio == 2.0
        assert r.max_drawdown == 0.2
        assert r.profit_factor == 2.5
        assert r.total_trades == 100
        assert r.total_return == 0.5
        assert r.complexity_penalty == pytest.approx(0.02)
        # New weights: 0.35*0.6 + 0.25*0.8 + 0.20*0.5 + 0.20*0.5 = 0.61
        assert r.raw_score == pytest.approx(0.61, abs=1e-6)
        assert r.adjusted_score == pytest.approx(0.61 - 0.02, abs=1e-6)
        assert r.passed_filters is True

    def test_broken_pool_is_reported_and_falls_back_to_sequential(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        from concurrent.futures import Executor

        from vibe_quant.discovery import fitness

        monkeypatch.setattr(fitness, "_parallel_broken", False)
        chroms = [_make_chromosome() for _ in range(3)]

        def bt_fn(_: StrategyChromosome) -> dict[str, Any]:
            return {
                "sharpe_ratio": 1.0,
                "max_drawdown": 0.1,
                "profit_factor": 1.5,
                "total_trades": 60,
            }

        class _BrokenPool(Executor):
            def submit(self, *_args: object, **_kwargs: object) -> None:  # type: ignore[override]
                raise RuntimeError("pool down")

        with caplog.at_level("WARNING", logger=fitness.logger.name):
            results = evaluate_population(chroms, bt_fn, max_workers=2, executor=_BrokenPool())

        assert results == evaluate_population(chroms, bt_fn)
        assert fitness._parallel_broken is True
        [record] = [r for r in caplog.records if "Parallel evaluation failed" in r.getMessage()]
        assert record.levelname == "WARNING"
        assert record.exc_info is not None and str(record.exc_info[1]) == "pool down"

    def test_filter_fn_integration(self) -> None:
        chrom = _make_chromosome()

        def bt_fn(_: StrategyChromosome) -> dict[str, Any]:
            return {
                "sharpe_ratio": 2.0,
                "max_drawdown": 0.1,
                "profit_factor": 3.0,
                "total_trades": 200,
            }

        def filter_fn(_c: StrategyChromosome, _bt: dict[str, Any]) -> dict[str, bool]:
            return {"DSR": True, "WFA": False, "K-Fold": True}

        results = evaluate_population([chrom], bt_fn, filter_fn=filter_fn)
        assert results[0].passed_filters is False
        assert results[0].filter_results == {"DSR": True, "WFA": False, "K-Fold": True}


# =============================================================================
# Edge cases
# =============================================================================


class TestSlTpPenalty:
    def test_no_penalty_balanced(self) -> None:
        """SL/TP ratio <= 5x → no penalty."""
        assert compute_sl_tp_penalty(sl_pct=5.0, tp_pct=5.0) == 0.0  # 1x
        assert compute_sl_tp_penalty(sl_pct=5.0, tp_pct=1.0) == 0.0  # 5x = threshold

    def test_penalty_above_threshold(self) -> None:
        """SL/TP ratio > 5x → penalty."""
        pen = compute_sl_tp_penalty(sl_pct=7.0, tp_pct=0.7)  # 10x
        assert pen > 0.0
        # (10 - 5) * 0.02 = 0.10
        assert pen == pytest.approx(0.10, abs=1e-3)

    def test_penalty_capped(self) -> None:
        """Extreme ratio should be capped."""
        pen = compute_sl_tp_penalty(sl_pct=10.0, tp_pct=0.5)  # 20x
        assert pen == pytest.approx(SL_TP_RATIO_PENALTY_CAP)

    def test_zero_tp(self) -> None:
        """TP=0 should not crash."""
        assert compute_sl_tp_penalty(sl_pct=5.0, tp_pct=0.0) == 0.0

    def test_min_trades_1m_constant(self) -> None:
        """MIN_TRADES_1M matches current policy (lowered to 50 for short windows)."""
        assert MIN_TRADES_1M >= MIN_TRADES
        assert MIN_TRADES_1M == 50

    def test_discovery_config_auto_min_trades_1m(self) -> None:
        """DiscoveryConfig should auto-set min_trades=100 for 1m timeframe."""
        from vibe_quant.discovery.pipeline import DiscoveryConfig

        cfg_1m = DiscoveryConfig(
            timeframe="1m", symbols=["BTCUSDT"], start_date="2026-01-01", end_date="2026-03-01"
        )
        assert cfg_1m.min_trades == MIN_TRADES_1M

        cfg_4h = DiscoveryConfig(
            timeframe="4h", symbols=["BTCUSDT"], start_date="2026-01-01", end_date="2026-03-01"
        )
        assert cfg_4h.min_trades == MIN_TRADES

    def test_discovery_config_explicit_min_trades_override(self) -> None:
        """Explicit min_trades should NOT be overridden by auto-detection."""
        from vibe_quant.discovery.pipeline import DiscoveryConfig

        cfg = DiscoveryConfig(
            timeframe="1m",
            min_trades=75,
            symbols=["BTCUSDT"],
            start_date="2026-01-01",
            end_date="2026-03-01",
        )
        assert cfg.min_trades == 75  # Should keep explicit value, not override to 100


class TestEvaluationErrorMarker:
    def test_evaluate_single_records_error_on_raise(self) -> None:
        def bt_fn(_: StrategyChromosome) -> dict[str, Any]:
            raise ValueError("boom")

        r = evaluate_population([_make_chromosome()], bt_fn)[0]
        assert r.error is not None
        assert "ValueError" in r.error
        assert "boom" in r.error
        assert r.adjusted_score == 0.0

    def test_parallel_future_failure_records_error(self) -> None:
        def bt_fn(_: StrategyChromosome) -> dict[str, Any]:  # local closure: unpicklable
            return {}

        chroms = [_make_chromosome() for _ in range(3)]
        results = evaluate_population(chroms, bt_fn, max_workers=2)
        assert len(results) == 3
        assert all(r.error for r in results)
        assert all(r.adjusted_score == 0.0 for r in results)

    def test_backtest_error_key_is_copied(self) -> None:
        def bt_fn(_: StrategyChromosome) -> dict[str, Any]:
            return {
                "sharpe_ratio": -1.0,
                "max_drawdown": 1.0,
                "profit_factor": 0.0,
                "total_trades": 0,
                "error": "RuntimeError: nt died",
            }

        r = evaluate_population([_make_chromosome()], bt_fn)[0]
        assert r.error == "RuntimeError: nt died"
