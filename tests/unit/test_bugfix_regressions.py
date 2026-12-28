"""Regression tests for backend bug fixes.

Each test verifies that a specific bug fix works correctly (not just that code runs).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

import pytest

from vibe_quant.db.state_manager import StateManager

if TYPE_CHECKING:
    from collections.abc import Generator


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def state_mgr(tmp_path: Path) -> Generator[StateManager]:
    mgr = StateManager(db_path=tmp_path / "test.db")
    _ = mgr.conn  # force schema init
    yield mgr
    mgr.close()


def _create_run(mgr: StateManager) -> int:
    sid = mgr.create_strategy(name="regtest", dsl_config={})
    return mgr.create_backtest_run(
        strategy_id=sid,
        run_mode="screening",
        symbols=["BTCUSDT-PERP"],
        timeframe="1h",
        start_date="2024-01-01",
        end_date="2024-12-31",
        parameters={},
    )


# ---------------------------------------------------------------------------
# 1. Equity curve uses actual starting_balance (regression: vibe-quant-bzp6)
# ---------------------------------------------------------------------------


class TestStartingBalance:
    """_get_starting_balance returns stored balance, not hardcoded 10000."""

    def test_fallback_to_default(self, state_mgr: StateManager) -> None:
        """When no starting_balance stored, falls back to the VENUE default.

        Must match validation.venue.DEFAULT_STARTING_BALANCE_USDT (1000) —
        the old 10k fallback mis-scaled equity/DD/monthly % by 10x.

        regression: vibe-quant-x401i
        """
        from vibe_quant.api.routers.results import _get_starting_balance
        from vibe_quant.validation.venue import DEFAULT_STARTING_BALANCE_USDT

        run_id = _create_run(state_mgr)
        # No backtest_results row at all
        balance = _get_starting_balance(state_mgr, run_id)
        assert balance == float(DEFAULT_STARTING_BALANCE_USDT) == 1_000.0


# ---------------------------------------------------------------------------
# 2b. DSR empirical variance inflates SR₀ beyond valid strategies (regression: vibe-quant-fici)
# ---------------------------------------------------------------------------


class TestDSREmpiricalVarianceFix:
    """DSR with empirical cross-strategy variance produced p=1.0 for Sharpe 3.56.

    Root cause: GA chromosomes have wildly different Sharpes (CCI threshold
    range [-200,200] → degenerate chromosomes → extreme dispersion). The
    paper's V[{SR_n}] measures within-strategy estimation noise, NOT
    cross-strategy dispersion.

    Fix: discovery pipeline uses theoretical 1/(T-1) variance + actual bar
    count instead of empirical cross-strategy variance + trade count proxy.
    """

    def test_sharpe_3_56_passes_with_theoretical_variance(self) -> None:
        from vibe_quant.overfitting.dsr import DeflatedSharpeRatio

        dsr = DeflatedSharpeRatio()
        # 4h bars over ~1 year (2025-03-07 to 2026-03-07)
        bar_count = 2190
        result = dsr.calculate(
            observed_sharpe=3.56,
            num_trials=500,
            num_observations=bar_count,
            # No trials_sharpe_variance → uses theoretical 1/(T-1)
        )
        assert result.is_significant, (
            f"Sharpe 3.56 should pass DSR with theoretical variance: "
            f"p={result.p_value:.4f}, SR₀={result.expected_max_sharpe:.4f}"
        )

    def test_sharpe_3_56_fails_with_inflated_empirical_variance(self) -> None:
        """Same strategy fails when empirical cross-strategy variance is used.

        This documents the bug — NOT a desired behavior.
        """
        from vibe_quant.overfitting.dsr import DeflatedSharpeRatio

        dsr = DeflatedSharpeRatio()
        # Typical GA cross-strategy variance with CCI: std(SR) ≈ 1.5 → var ≈ 2.25
        result = dsr.calculate(
            observed_sharpe=3.56,
            num_trials=500,
            num_observations=2190,
            trials_sharpe_variance=2.25,  # cross-strategy, NOT estimation noise
        )
        # This FAILS — documenting the broken behavior
        assert not result.is_significant, (
            "Empirical cross-strategy variance should make DSR overly strict"
        )
        assert result.p_value > 0.5
