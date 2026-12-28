"""Unit tests for Deflated Sharpe Ratio (DSR) module."""

import math

import pytest

from vibe_quant.overfitting.dsr import (
    EULER_MASCHERONI,
    DeflatedSharpeRatio,
    DSRResult,
    calculate_dsr,
)


@pytest.fixture
def dsr() -> DeflatedSharpeRatio:
    return DeflatedSharpeRatio()


class TestDeflatedSharpeRatioInit:
    def test_default_significance(self) -> None:
        dsr = DeflatedSharpeRatio()
        assert dsr.significance_level == 0.05

    def test_zero_significance_raises(self) -> None:
        with pytest.raises(ValueError, match="significance_level must be in"):
            DeflatedSharpeRatio(significance_level=0.0)

    def test_one_significance_raises(self) -> None:
        with pytest.raises(ValueError, match="significance_level must be in"):
            DeflatedSharpeRatio(significance_level=1.0)

    def test_negative_significance_raises(self) -> None:
        with pytest.raises(ValueError, match="significance_level must be in"):
            DeflatedSharpeRatio(significance_level=-0.05)


class TestInputValidation:
    def test_zero_trials_raises(self, dsr: DeflatedSharpeRatio) -> None:
        with pytest.raises(ValueError, match="num_trials must be >= 1"):
            dsr.calculate(observed_sharpe=1.0, num_trials=0, num_observations=100)

    def test_negative_trials_raises(self, dsr: DeflatedSharpeRatio) -> None:
        with pytest.raises(ValueError, match="num_trials must be >= 1"):
            dsr.calculate(observed_sharpe=1.0, num_trials=-5, num_observations=100)

    def test_one_observation_raises(self, dsr: DeflatedSharpeRatio) -> None:
        """One observation raises ValueError (need >= 2 for variance)."""
        with pytest.raises(ValueError, match="num_observations must be >= 2"):
            dsr.calculate(observed_sharpe=1.0, num_trials=10, num_observations=1)

    def test_zero_observations_raises(self, dsr: DeflatedSharpeRatio) -> None:
        with pytest.raises(ValueError, match="num_observations must be >= 2"):
            dsr.calculate(observed_sharpe=1.0, num_trials=10, num_observations=0)

    def test_invalid_kurtosis_raises(self, dsr: DeflatedSharpeRatio) -> None:
        with pytest.raises(ValueError, match="kurtosis must be >= 1"):
            dsr.calculate(
                observed_sharpe=1.0,
                num_trials=10,
                num_observations=100,
                kurtosis=0.5,
            )


class TestExpectedMaxSharpe:
    def test_more_trials_higher_expected_max(self, dsr: DeflatedSharpeRatio) -> None:
        result_10 = dsr.calculate(observed_sharpe=1.0, num_trials=10, num_observations=252)
        result_100 = dsr.calculate(observed_sharpe=1.0, num_trials=100, num_observations=252)
        result_1000 = dsr.calculate(observed_sharpe=1.0, num_trials=1000, num_observations=252)

        assert result_100.expected_max_sharpe > result_10.expected_max_sharpe
        assert result_1000.expected_max_sharpe > result_100.expected_max_sharpe

    def test_expected_max_sharpe_reasonable_magnitude(self, dsr: DeflatedSharpeRatio) -> None:
        """Expected max Sharpe scaled by 1/sqrt(T-1) for typical N."""
        # For N=100, T=252: E[max(Z)]~3.03 / sqrt(251) ~ 0.19
        result = dsr.calculate(observed_sharpe=1.0, num_trials=100, num_observations=252)
        assert 0.1 < result.expected_max_sharpe < 0.3

        # For N=1000, T=252: E[max(Z)]~3.72 / sqrt(251) ~ 0.23
        result = dsr.calculate(observed_sharpe=1.0, num_trials=1000, num_observations=252)
        assert 0.15 < result.expected_max_sharpe < 0.35


def _estimator_variance(result: DSRResult) -> float:
    """The Sharpe estimator variance ``calculate`` used, solved from its z-score."""
    gap = result.observed_sharpe - result.expected_max_sharpe
    return (gap / result.deflated_sharpe) ** 2


class TestSharpeVariance:
    def test_variance_with_normal_returns(self, dsr: DeflatedSharpeRatio) -> None:
        # Var(SR) = (1 + 0.5*SR^2) / (T-1) for normal returns
        result = dsr.calculate(
            observed_sharpe=1.0,
            num_trials=1,
            num_observations=101,
            skewness=0.0,
            kurtosis=3.0,
        )
        expected_var = (1 + 0.5 * 1.0**2) / 100
        assert abs(_estimator_variance(result) - expected_var) < 1e-10

    def test_skewness_affects_variance(self, dsr: DeflatedSharpeRatio) -> None:
        result_no_skew = dsr.calculate(
            observed_sharpe=2.0,
            num_trials=1,
            num_observations=252,
            skewness=0.0,
            kurtosis=3.0,
        )
        result_pos_skew = dsr.calculate(
            observed_sharpe=2.0,
            num_trials=1,
            num_observations=252,
            skewness=1.0,  # Positive skew
            kurtosis=3.0,
        )
        # Formula: -skew*SR term, so positive skew reduces numerator
        assert _estimator_variance(result_pos_skew) < _estimator_variance(result_no_skew)

    def test_fat_tails_increase_variance(self, dsr: DeflatedSharpeRatio) -> None:
        result_normal = dsr.calculate(
            observed_sharpe=1.5,
            num_trials=1,
            num_observations=252,
            skewness=0.0,
            kurtosis=3.0,
        )
        result_fat = dsr.calculate(
            observed_sharpe=1.5,
            num_trials=1,
            num_observations=252,
            skewness=0.0,
            kurtosis=6.0,  # Fat tails
        )
        # Formula: (excess_kurt/4)*SR^2 term
        assert _estimator_variance(result_fat) > _estimator_variance(result_normal)


class TestDSRCalculation:
    """Tests for full DSR calculation."""

    def test_high_sharpe_single_trial_significant(self, dsr: DeflatedSharpeRatio) -> None:
        """High Sharpe with single trial should be significant."""
        result = dsr.calculate(
            observed_sharpe=3.0,  # Very high
            num_trials=1,  # No multiple testing
            num_observations=252,
        )
        # Expected max = 0 for N=1, so DSR = SR / sqrt(var)
        # Should be highly significant
        assert result.is_significant
        assert result.p_value < 0.01

    def test_low_sharpe_many_trials_not_significant(self, dsr: DeflatedSharpeRatio) -> None:
        """Low Sharpe from many trials with few observations -> not significant."""
        result = dsr.calculate(
            observed_sharpe=0.15,
            num_trials=10000,
            num_observations=30,
        )
        # Expected max Sharpe for 10000 trials, T=30: ~4.3/sqrt(29) ~ 0.80
        # 0.15 < 0.80, so not significant
        assert not result.is_significant
        assert result.p_value > 0.05

    def test_negative_sharpe_not_significant(self, dsr: DeflatedSharpeRatio) -> None:
        """Negative Sharpe is never significant."""
        result = dsr.calculate(
            observed_sharpe=-0.5,
            num_trials=10,
            num_observations=252,
        )
        assert not result.is_significant
        assert result.p_value > 0.5

    def test_deflated_sharpe_below_zero_when_sr_below_expected(
        self, dsr: DeflatedSharpeRatio
    ) -> None:
        """Deflated Sharpe < 0 when observed < expected max."""
        result = dsr.calculate(
            observed_sharpe=0.05,
            num_trials=10000,
            num_observations=10,
        )
        assert result.deflated_sharpe < 0
        assert result.observed_sharpe < result.expected_max_sharpe


class TestConvenienceMethods:
    def test_passes_threshold_95(self, dsr: DeflatedSharpeRatio) -> None:
        # Very high Sharpe, few trials = high confidence
        result = dsr.calculate(
            observed_sharpe=5.0,
            num_trials=10,
            num_observations=500,
        )
        assert dsr.passes_threshold(result, threshold=0.95)

        # Low Sharpe, many trials, few observations = low confidence
        result_low = dsr.calculate(
            observed_sharpe=0.1,
            num_trials=1000,
            num_observations=10,
        )
        assert not dsr.passes_threshold(result_low, threshold=0.95)


class TestConvenienceFunction:
    def test_calculate_dsr_matches_class(self) -> None:
        dsr = DeflatedSharpeRatio(significance_level=0.05)
        result_class = dsr.calculate(
            observed_sharpe=1.5,
            num_trials=50,
            num_observations=252,
            skewness=0.5,
            kurtosis=4.0,
        )
        result_func = calculate_dsr(
            observed_sharpe=1.5,
            num_trials=50,
            num_observations=252,
            skewness=0.5,
            kurtosis=4.0,
            significance_level=0.05,
        )
        assert result_class.deflated_sharpe == result_func.deflated_sharpe
        assert result_class.p_value == result_func.p_value
        assert result_class.is_significant == result_func.is_significant


class TestEdgeCases:
    def test_zero_sharpe(self, dsr: DeflatedSharpeRatio) -> None:
        result = dsr.calculate(
            observed_sharpe=0.0,
            num_trials=10,
            num_observations=252,
        )
        assert not result.is_significant
        assert result.deflated_sharpe < 0  # 0 < expected_max

    def test_very_high_num_trials(self, dsr: DeflatedSharpeRatio) -> None:
        result = dsr.calculate(
            observed_sharpe=5.0,
            num_trials=1_000_000,
            num_observations=252,
        )
        # Expected max for 1M trials, T=252: ~5.26/sqrt(251) ~ 0.33
        assert result.expected_max_sharpe > 0.2
        assert not math.isnan(result.deflated_sharpe)

    def test_very_few_observations(self, dsr: DeflatedSharpeRatio) -> None:
        result = dsr.calculate(
            observed_sharpe=2.0,
            num_trials=10,
            num_observations=2,
        )
        # With T=2, variance = numerator / 1 which is large
        assert _estimator_variance(result) > 1.0
        assert not math.isnan(result.p_value)

    def test_extreme_skewness(self, dsr: DeflatedSharpeRatio) -> None:
        result = dsr.calculate(
            observed_sharpe=1.0,
            num_trials=10,
            num_observations=252,
            skewness=5.0,  # Very skewed
            kurtosis=3.0,
        )
        assert not math.isnan(result.deflated_sharpe)

    def test_very_high_kurtosis(self, dsr: DeflatedSharpeRatio) -> None:
        result = dsr.calculate(
            observed_sharpe=1.0,
            num_trials=10,
            num_observations=252,
            skewness=0.0,
            kurtosis=50.0,  # Extreme fat tails
        )
        assert not math.isnan(result.deflated_sharpe)
        # High kurtosis increases variance
        result_normal = dsr.calculate(
            observed_sharpe=1.0,
            num_trials=10,
            num_observations=252,
            skewness=0.0,
            kurtosis=3.0,
        )
        assert _estimator_variance(result) > _estimator_variance(result_normal)


class TestSpecCompliance:
    """Tests verifying compliance with SPEC.md requirements."""

    def test_rejects_lucky_sharpe_with_many_trials(self) -> None:
        dsr = DeflatedSharpeRatio()

        # Low Sharpe, many trials, few observations -> likely luck
        result = dsr.calculate(
            observed_sharpe=0.2,
            num_trials=10000,
            num_observations=20,
        )

        # Should NOT pass - this Sharpe is likely from multiple testing
        assert not dsr.passes_threshold(result, threshold=0.95)
        assert result.p_value > 0.5


class TestTrialsSharpeVariance:
    """Tests that SR₀ uses empirical trial variance when provided.

    Paper: SR₀ = E[{SR_n}] + sqrt(V[{SR_n}]) × maxZ(N)
    When trials_sharpe_variance is provided, it should be used instead of 1/(T-1).
    """

    def test_trial_variance_matches_paper_formula(self, dsr: DeflatedSharpeRatio) -> None:
        """SR₀ = sqrt(V_emp) × maxZ(N) when mean_sr=0."""
        from statistics import NormalDist

        gamma = EULER_MASCHERONI
        _norm = NormalDist(0, 1)

        T = 252
        N = 50
        V_emp = 0.02  # Empirical variance of trial Sharpes

        result = dsr.calculate(
            observed_sharpe=1.0,
            num_trials=N,
            num_observations=T,
            trials_sharpe_variance=V_emp,
        )

        maxZ = (1 - gamma) * _norm.inv_cdf(1 - 1 / N) + gamma * _norm.inv_cdf(1 - 1 / (N * math.e))
        expected_sr0 = math.sqrt(V_emp) * maxZ

        assert abs(result.expected_max_sharpe - expected_sr0) < 1e-6, (
            f"SR₀ got {result.expected_max_sharpe:.6f}, expected {expected_sr0:.6f}"
        )

    def test_none_trial_variance_uses_theoretical(self, dsr: DeflatedSharpeRatio) -> None:
        """When trials_sharpe_variance=None, fall back to 1/(T-1)."""
        T = 252
        N = 50

        result_none = dsr.calculate(
            observed_sharpe=1.0,
            num_trials=N,
            num_observations=T,
            trials_sharpe_variance=None,
        )
        result_theoretical = dsr.calculate(
            observed_sharpe=1.0,
            num_trials=N,
            num_observations=T,
            trials_sharpe_variance=1.0 / (T - 1),
        )
        assert abs(result_none.expected_max_sharpe - result_theoretical.expected_max_sharpe) < 1e-10

    def test_dsr_more_conservative_with_fat_tail_variance(self, dsr: DeflatedSharpeRatio) -> None:
        T = 252
        N = 200
        # Strategy with moderate Sharpe
        sr = 0.4

        # With theoretical variance: should pass
        result_thin = dsr.calculate(
            observed_sharpe=sr,
            num_trials=N,
            num_observations=T,
        )
        # With 5x empirical variance (fat-tailed crypto): should be harder
        result_fat = dsr.calculate(
            observed_sharpe=sr,
            num_trials=N,
            num_observations=T,
            trials_sharpe_variance=5.0 / (T - 1),
        )
        # Fat-tail version should have higher p-value (less significant)
        assert result_fat.p_value > result_thin.p_value


# ---------------------------------------------------------------------------
# DSR inputs from the daily series NT's Sharpe uses
# ---------------------------------------------------------------------------


def test_daily_sharpe_inputs_matches_nt_sharpe() -> None:
    import numpy as np
    from nautilus_trader.core.nautilus_pyo3 import SharpeRatio
    from scipy import stats

    from vibe_quant.metrics import daily_balance_returns
    from vibe_quant.overfitting.dsr import daily_sharpe_inputs

    day = 86_400 * 1_000_000_000
    rng = np.random.default_rng(7)
    start, end = 19_000 * day, 19_400 * day
    events = [
        (int(start + rng.integers(0, 400) * day + 3600), float(rng.normal(2.0, 30.0)))
        for _ in range(150)
    ]
    nt_dict = daily_balance_returns(1000.0, events, start, end)
    values = [nt_dict[k] for k in sorted(nt_dict)]
    assert len(values) == 399  # every day after the first

    sr, skew, kurt = daily_sharpe_inputs(values)
    nt_sr = SharpeRatio().calculate_from_returns(nt_dict)
    assert nt_sr is not None
    assert sr * math.sqrt(252.0) == pytest.approx(nt_sr, rel=1e-12)
    x = np.asarray(values)
    assert skew == pytest.approx(float(stats.skew(x, bias=False)), rel=1e-12)
    assert kurt == pytest.approx(float(stats.kurtosis(x, bias=False)) + 3.0, rel=1e-12)
    # flat / too short -> neutral inputs
    assert daily_sharpe_inputs([0.0] * 50) == (0.0, 0.0, 3.0)
    assert daily_sharpe_inputs([0.01]) == (0.0, 0.0, 3.0)
    assert daily_sharpe_inputs([0.01, -0.02, 0.03]) == (0.0, 0.0, 3.0)
