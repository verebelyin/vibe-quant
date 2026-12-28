from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import pytest

from vibe_quant.overfitting.wfa import (
    WalkForwardAnalysis,
    WFAConfig,
    WFAResult,
    WFAWindow,
)

# -- Mock Backtest Runner --


@dataclass
class MockBacktestResult:
    sharpe: float
    total_return: float
    params: dict[str, object]


class MockRunner:
    def __init__(
        self,
        is_results: list[MockBacktestResult] | None = None,
        oos_results: list[MockBacktestResult] | None = None,
    ) -> None:
        self._is_results = is_results or []
        self._oos_results = oos_results or []
        self.optimize_calls: list[tuple[str, date, date, dict[str, list[object]]]] = []
        self.backtest_calls: list[tuple[str, date, date, dict[str, object]]] = []
        self._optimize_idx = 0
        self._backtest_idx = 0

    def optimize(
        self,
        strategy_id: str,
        start_date: date,
        end_date: date,
        param_grid: dict[str, list[object]],
    ) -> tuple[dict[str, object], float, float]:
        self.optimize_calls.append((strategy_id, start_date, end_date, param_grid))

        if self._optimize_idx < len(self._is_results):
            r = self._is_results[self._optimize_idx]
            self._optimize_idx += 1
            return r.params, r.sharpe, r.total_return

        # Default result
        return {"fast_period": 10}, 1.5, 20.0

    def backtest(
        self,
        strategy_id: str,
        start_date: date,
        end_date: date,
        params: dict[str, object],
    ) -> tuple[float, float]:
        self.backtest_calls.append((strategy_id, start_date, end_date, params))

        if self._backtest_idx < len(self._oos_results):
            r = self._oos_results[self._backtest_idx]
            self._backtest_idx += 1
            return r.sharpe, r.total_return

        # Default result
        return 1.0, 15.0


# -- WFAConfig Tests --


class TestWFAConfig:
    def test_default_config(self) -> None:
        cfg = WFAConfig.default()
        assert cfg.in_sample_days == 270
        assert cfg.out_of_sample_days == 90
        assert cfg.step_days == 30
        assert cfg.min_windows == 8
        assert cfg.min_consistency == 0.5
        assert cfg.min_efficiency == 0.5

    def test_invalid_in_sample_days(self) -> None:
        with pytest.raises(ValueError, match="in_sample_days must be positive"):
            WFAConfig(in_sample_days=0, out_of_sample_days=30, step_days=10)

        with pytest.raises(ValueError, match="in_sample_days must be positive"):
            WFAConfig(in_sample_days=-10, out_of_sample_days=30, step_days=10)

    def test_invalid_out_of_sample_days(self) -> None:
        with pytest.raises(ValueError, match="out_of_sample_days must be positive"):
            WFAConfig(in_sample_days=90, out_of_sample_days=0, step_days=10)

    def test_invalid_step_days(self) -> None:
        with pytest.raises(ValueError, match="step_days must be positive"):
            WFAConfig(in_sample_days=90, out_of_sample_days=30, step_days=0)

    def test_invalid_min_windows(self) -> None:
        with pytest.raises(ValueError, match="min_windows must be at least 1"):
            WFAConfig(in_sample_days=90, out_of_sample_days=30, step_days=10, min_windows=0)

    def test_invalid_min_consistency(self) -> None:
        with pytest.raises(ValueError, match="min_consistency must be in"):
            WFAConfig(
                in_sample_days=90,
                out_of_sample_days=30,
                step_days=10,
                min_consistency=-0.1,
            )


# -- WFAWindow Tests --


class TestWFAWindow:
    """Tests for WFAWindow calculations."""

    def test_is_oos_profitable_false(self) -> None:
        """Not profitable when OOS return <= 0."""
        window = WFAWindow(
            window_index=0,
            is_start_date="2023-01-01",
            is_end_date="2023-09-30",
            oos_start_date="2023-10-01",
            oos_end_date="2023-12-31",
            is_sharpe=1.5,
            oos_sharpe=-0.5,
            is_return=25.0,
            oos_return=-10.0,
            best_params={},
        )
        assert window.is_oos_profitable is False

        # Zero return = not profitable
        window2 = WFAWindow(
            window_index=0,
            is_start_date="2023-01-01",
            is_end_date="2023-09-30",
            oos_start_date="2023-10-01",
            oos_end_date="2023-12-31",
            is_sharpe=1.5,
            oos_sharpe=0.0,
            is_return=25.0,
            oos_return=0.0,
            best_params={},
        )
        assert window2.is_oos_profitable is False

    def test_sharpe_degradation(self) -> None:
        """Sharpe degradation = (IS - OOS) / |IS|."""
        window = WFAWindow(
            window_index=0,
            is_start_date="2023-01-01",
            is_end_date="2023-09-30",
            oos_start_date="2023-10-01",
            oos_end_date="2023-12-31",
            is_sharpe=2.0,
            oos_sharpe=1.0,
            is_return=20.0,
            oos_return=10.0,
            best_params={},
        )
        # (2.0 - 1.0) / 2.0 = 0.5
        assert window.sharpe_degradation == 0.5

    def test_sharpe_degradation_negative_is(self) -> None:
        """Degradation uses absolute IS value."""
        window = WFAWindow(
            window_index=0,
            is_start_date="2023-01-01",
            is_end_date="2023-09-30",
            oos_start_date="2023-10-01",
            oos_end_date="2023-12-31",
            is_sharpe=-1.0,
            oos_sharpe=-0.5,
            is_return=-10.0,
            oos_return=-5.0,
            best_params={},
        )
        # (-1.0 - (-0.5)) / |-1.0| = -0.5
        assert window.sharpe_degradation == -0.5

    @pytest.mark.parametrize(
        ("oos_sharpe", "expected"),
        [(1.0, -1.0), (-1.0, 1.0), (0.0, 0.0)],
        ids=["improvement", "degradation", "no-change"],
    )
    def test_sharpe_degradation_zero_is(self, oos_sharpe: float, expected: float) -> None:
        """Handles zero IS Sharpe."""
        window = WFAWindow(
            window_index=0,
            is_start_date="2023-01-01",
            is_end_date="2023-09-30",
            oos_start_date="2023-10-01",
            oos_end_date="2023-12-31",
            is_sharpe=0.0,
            oos_sharpe=oos_sharpe,
            is_return=0.0,
            oos_return=0.0,
            best_params={},
        )
        assert window.sharpe_degradation == expected


# -- Window Generation Tests --


class TestWindowGeneration:
    def test_basic_window_generation(self) -> None:
        cfg = WFAConfig(
            in_sample_days=90,
            out_of_sample_days=30,
            step_days=30,
            min_windows=1,
        )
        wfa = WalkForwardAnalysis(config=cfg)

        # 360 days = 12 months
        # Window = 90 IS + 30 OOS = 120 days
        # Starting positions: 0, 30, 60, 90, 120, 150, 180, 210 (240 would exceed)
        # Each needs 120 days from start
        # Position 0: needs days 0-119 -> OOS ends at 119
        # Position 210: needs days 210-329 -> OOS ends at 329 (within 359)
        # Position 240: needs days 240-359 -> OOS ends at 359 = day 360 (valid)
        data_start = date(2023, 1, 1)
        data_end = data_start + timedelta(days=359)  # 360 days

        windows = wfa.generate_windows(data_start, data_end)

        assert len(windows) == 9

        is_start, is_end, oos_start, oos_end = windows[0]
        assert is_start == date(2023, 1, 1)
        # IS spans day 0 to day 89 = 90 days, so end = start + 89 days = Mar 31
        assert is_end == date(2023, 3, 31)
        assert oos_start == date(2023, 4, 1)
        # OOS spans day 90 to day 119 = 30 days, so end = oos_start + 29 days = Apr 30
        assert oos_end == date(2023, 4, 30)

    def test_insufficient_data(self) -> None:
        cfg = WFAConfig(
            in_sample_days=270,
            out_of_sample_days=90,
            step_days=30,
            min_windows=1,
        )
        wfa = WalkForwardAnalysis(config=cfg)

        data_start = date(2023, 1, 1)
        data_end = date(2023, 6, 1)  # ~150 days, needs 360

        with pytest.raises(ValueError, match="Data range.*too short"):
            wfa.generate_windows(data_start, data_end)

    def test_exact_fit_single_window(self) -> None:
        cfg = WFAConfig(
            in_sample_days=90,
            out_of_sample_days=30,
            step_days=30,
            min_windows=1,
        )
        wfa = WalkForwardAnalysis(config=cfg)

        # Exactly 120 days = one window
        data_start = date(2023, 1, 1)
        data_end = data_start + timedelta(days=119)

        windows = wfa.generate_windows(data_start, data_end)
        assert len(windows) == 1


# -- WFA Run Tests --


class TestWFARun:
    def test_run_without_runner_raises(self) -> None:
        cfg = WFAConfig(in_sample_days=90, out_of_sample_days=30, step_days=30, min_windows=1)
        wfa = WalkForwardAnalysis(config=cfg)

        with pytest.raises(ValueError, match="BacktestRunner must be set"):
            wfa.run(
                "test_strategy",
                date(2023, 1, 1),
                date(2023, 12, 31),
                {"param": [1, 2, 3]},
            )

    def test_run_insufficient_windows_raises(self) -> None:
        cfg = WFAConfig(
            in_sample_days=90,
            out_of_sample_days=30,
            step_days=30,
            min_windows=10,  # Require 10 windows
        )
        runner = MockRunner()
        wfa = WalkForwardAnalysis(config=cfg, runner=runner)

        # Data only supports 2 windows
        data_start = date(2023, 1, 1)
        data_end = data_start + timedelta(days=149)  # ~150 days = 2 windows

        with pytest.raises(ValueError, match="Only 2 windows.*minimum 10"):
            wfa.run("test", data_start, data_end, {})

    def test_run_calls_runner_correctly(self) -> None:
        cfg = WFAConfig(
            in_sample_days=90,
            out_of_sample_days=30,
            step_days=60,
            min_windows=2,
        )

        is_results = [
            MockBacktestResult(sharpe=1.5, total_return=20.0, params={"fast": 10}),
            MockBacktestResult(sharpe=1.8, total_return=25.0, params={"fast": 12}),
        ]
        oos_results = [
            MockBacktestResult(sharpe=1.0, total_return=10.0, params={}),
            MockBacktestResult(sharpe=1.2, total_return=12.0, params={}),
        ]

        runner = MockRunner(is_results=is_results, oos_results=oos_results)
        wfa = WalkForwardAnalysis(config=cfg, runner=runner)

        data_start = date(2023, 1, 1)
        data_end = data_start + timedelta(days=239)  # Supports 2-3 windows
        param_grid: dict[str, list[object]] = {"fast_period": [5, 10, 15]}

        result = wfa.run("test_strategy", data_start, data_end, param_grid)

        assert len(runner.optimize_calls) == result.num_windows
        for call in runner.optimize_calls:
            assert call[0] == "test_strategy"
            assert call[3] == param_grid

        assert len(runner.backtest_calls) == result.num_windows

        # Verify best params passed to backtest
        assert runner.backtest_calls[0][3] == {"fast": 10}
        assert runner.backtest_calls[1][3] == {"fast": 12}

    def test_run_returns_correct_result(self) -> None:
        cfg = WFAConfig(
            in_sample_days=90,
            out_of_sample_days=30,
            step_days=30,
            min_windows=3,
            min_consistency=0.5,
        )

        # 3 windows: 2 profitable, 1 loss
        is_results = [
            MockBacktestResult(sharpe=2.0, total_return=20.0, params={"p": 1}),
            MockBacktestResult(sharpe=1.5, total_return=15.0, params={"p": 2}),
            MockBacktestResult(sharpe=1.8, total_return=18.0, params={"p": 3}),
        ]
        oos_results = [
            MockBacktestResult(sharpe=1.0, total_return=8.0, params={}),
            MockBacktestResult(sharpe=0.8, total_return=6.0, params={}),
            MockBacktestResult(sharpe=-0.2, total_return=-3.0, params={}),
        ]

        runner = MockRunner(is_results=is_results, oos_results=oos_results)
        wfa = WalkForwardAnalysis(config=cfg, runner=runner)

        # Window requires 120 days (90 IS + 30 OOS)
        # 3 windows with 30-day step: start at day 0, 30, 60
        # Window 2 ends at day 60 + 119 = 179
        # Window 3 would start at day 90, end at day 209 -- just beyond 179
        # So 180 days gives exactly 3 windows (days 0-179)
        data_start = date(2023, 1, 1)
        data_end = data_start + timedelta(days=179)

        result = wfa.run("test", data_start, data_end, {})

        assert result.num_windows == 3
        assert result.num_profitable_windows == 2  # 8 > 0, 6 > 0, -3 < 0

        # OOS Sharpe avg = (1.0 + 0.8 - 0.2) / 3 = 0.533...
        assert abs(result.aggregated_oos_sharpe - 0.5333) < 0.01

        # OOS Return avg = (8 + 6 - 3) / 3 = 3.67
        assert abs(result.aggregated_oos_return - 3.67) < 0.1

        # Length-normalized: IS windows are 90 days, OOS 30 days
        # mean IS/day = (53/3)/90, mean OOS/day = (11/3)/30 -> 0.6226
        assert result.efficiency == pytest.approx((11 / 3 / 30) / (53 / 3 / 90), rel=1e-12)

        # Consistency = 2/3 = 0.667
        assert abs(result.consistency_ratio - 0.667) < 0.01


# -- Robustness Tests --


class TestRobustnessCheck:
    def test_robust_strategy(self) -> None:
        cfg = WFAConfig(
            in_sample_days=90,
            out_of_sample_days=30,
            step_days=30,
            min_windows=2,
            min_consistency=0.5,
        )

        is_results = [
            MockBacktestResult(sharpe=1.5, total_return=15.0, params={}),
            MockBacktestResult(sharpe=1.6, total_return=16.0, params={}),
        ]
        oos_results = [
            MockBacktestResult(sharpe=1.2, total_return=10.0, params={}),
            MockBacktestResult(sharpe=1.0, total_return=8.0, params={}),
        ]

        runner = MockRunner(is_results=is_results, oos_results=oos_results)
        wfa = WalkForwardAnalysis(config=cfg, runner=runner)

        result = wfa.run("test", date(2023, 1, 1), date(2023, 5, 30), {})

        assert result.is_robust is True
        # Consistency = 2/2 = 1.0 > 0.5

    def test_fails_weak_oos(self) -> None:
        """Weak OOS fails robustness.

        The strategy fails on length-normalized efficiency: (2.2/30) / (15/90) = 0.44 < 0.5.
        """
        cfg = WFAConfig(
            in_sample_days=90,
            out_of_sample_days=30,
            step_days=30,
            min_windows=2,
        )

        is_results = [
            MockBacktestResult(sharpe=1.5, total_return=15.0, params={}),
            MockBacktestResult(sharpe=1.5, total_return=15.0, params={}),
        ]
        oos_results = [
            MockBacktestResult(sharpe=0.3, total_return=2.0, params={}),
            MockBacktestResult(sharpe=0.5, total_return=2.4, params={}),
        ]

        runner = MockRunner(is_results=is_results, oos_results=oos_results)
        wfa = WalkForwardAnalysis(config=cfg, runner=runner)

        result = wfa.run("test", date(2023, 1, 1), date(2023, 5, 30), {})

        assert result.is_robust is False
        assert result.aggregated_oos_sharpe < 1.0


# -- Edge Cases --


def _run_two_window_wfa(
    is_results: list[MockBacktestResult], oos_results: list[MockBacktestResult]
) -> WFAResult:
    cfg = WFAConfig(in_sample_days=90, out_of_sample_days=30, step_days=30, min_windows=2)
    runner = MockRunner(is_results=is_results, oos_results=oos_results)
    return WalkForwardAnalysis(config=cfg, runner=runner).run(
        "test", date(2023, 1, 1), date(2023, 5, 30), {}
    )


class TestEdgeCases:
    def test_near_zero_is_return_zeros_efficiency(self) -> None:
        """Near-zero IS return triggers the guard (no real IS edge)."""
        is_results = [
            MockBacktestResult(sharpe=0.1, total_return=0.0001, params={}),
            MockBacktestResult(sharpe=0.1, total_return=0.0001, params={}),
        ]
        oos_results = [
            MockBacktestResult(sharpe=2.0, total_return=5.0, params={}),
            MockBacktestResult(sharpe=2.0, total_return=5.0, params={}),
        ]
        result = _run_two_window_wfa(is_results, oos_results)
        assert result.efficiency == 0.0

    def test_efficiency_is_capped(self) -> None:
        is_results = [
            MockBacktestResult(sharpe=1.0, total_return=1.0, params={}),
            MockBacktestResult(sharpe=1.0, total_return=1.0, params={}),
        ]
        oos_results = [
            MockBacktestResult(sharpe=3.0, total_return=100.0, params={}),
            MockBacktestResult(sharpe=3.0, total_return=100.0, params={}),
        ]
        result = _run_two_window_wfa(is_results, oos_results)
        assert result.efficiency == 5.0


# -- Report Generation Tests --


class TestNegativeIsPositiveOos:
    """Negative IS + profitable OOS must NOT auto-pass.

    Supersedes vibe-quant-a2b3q's old "max efficiency" rule: a strategy that loses
    in-sample has no edge to retain -- the 5.0 grant let a strategy losing
    18.6% overall pass WFA.

    regression: vibe-quant-e70tl.10
    """

    def test_negative_is_positive_oos_is_not_efficient(self) -> None:
        cfg = WFAConfig(
            in_sample_days=90,
            out_of_sample_days=30,
            step_days=30,
            min_windows=2,
        )
        is_results = [
            MockBacktestResult(sharpe=-0.5, total_return=-5.0, params={}),
            MockBacktestResult(sharpe=-0.5, total_return=-5.0, params={}),
        ]
        oos_results = [
            MockBacktestResult(sharpe=1.0, total_return=5.0, params={}),
            MockBacktestResult(sharpe=1.0, total_return=5.0, params={}),
        ]
        runner = MockRunner(is_results=is_results, oos_results=oos_results)
        wfa = WalkForwardAnalysis(config=cfg, runner=runner)
        result = wfa.run("test", date(2023, 1, 1), date(2023, 5, 30), {})
        assert result.efficiency == 0.0
        assert result.is_robust is False
