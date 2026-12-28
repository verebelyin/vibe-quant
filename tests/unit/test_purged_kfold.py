"""Unit tests for Purged K-Fold Cross-Validation."""

from __future__ import annotations

import pytest

from vibe_quant.overfitting.purged_kfold import (
    CVConfig,
    FoldResult,
    PurgedKFold,
    PurgedKFoldCV,
)

# --- PurgedKFold Tests ---


class TestPurgedKFoldInit:
    def test_n_splits_one_raises(self) -> None:
        with pytest.raises(ValueError, match="n_splits must be >= 2"):
            PurgedKFold(n_splits=1)

    def test_negative_purge_pct_raises(self) -> None:
        with pytest.raises(ValueError, match="purge_pct must be in"):
            PurgedKFold(purge_pct=-0.01)

    def test_purge_pct_one_raises(self) -> None:
        with pytest.raises(ValueError, match="purge_pct must be in"):
            PurgedKFold(purge_pct=1.0)

    def test_negative_embargo_pct_raises(self) -> None:
        with pytest.raises(ValueError, match="embargo_pct must be in"):
            PurgedKFold(embargo_pct=-0.01)

    def test_embargo_pct_one_raises(self) -> None:
        with pytest.raises(ValueError, match="embargo_pct must be in"):
            PurgedKFold(embargo_pct=1.0)


class TestPurgedKFoldSplit:
    def test_correct_number_of_splits(self) -> None:
        kfold = PurgedKFold(n_splits=5, purge_pct=0.0, embargo_pct=0.0)
        splits = list(kfold.split(100))
        assert len(splits) == 5

    def test_all_samples_covered_in_test(self) -> None:
        kfold = PurgedKFold(n_splits=5, purge_pct=0.0, embargo_pct=0.0)
        n_samples = 100
        all_test_indices: set[int] = set()

        for _, test_idx in kfold.split(n_samples):
            for idx in test_idx:
                assert idx not in all_test_indices, f"Index {idx} in multiple test sets"
                all_test_indices.add(idx)

        assert all_test_indices == set(range(n_samples))

    def test_train_indices_less_than_test_with_gap(self) -> None:
        kfold = PurgedKFold(n_splits=3, purge_pct=0.05, embargo_pct=0.05)
        n_samples = 1000

        for train_idx, test_idx in kfold.split(n_samples):
            # Get train indices that are less than min test index
            min_test = min(test_idx)
            max_test = max(test_idx)

            # Train indices should either be:
            # 1. Less than min_test - purge_gap (before test)
            # 2. Greater than max_test + embargo_gap (after test)
            for t_idx in train_idx:
                # Either before test (with purge gap) or after test (with embargo gap)
                assert t_idx < min_test or t_idx > max_test, (
                    f"Train index {t_idx} overlaps test range [{min_test}, {max_test}]"
                )

    def test_too_few_samples_raises(self) -> None:
        kfold = PurgedKFold(n_splits=5, purge_pct=0.1, embargo_pct=0.1)
        with pytest.raises(ValueError, match="Not enough samples"):
            list(kfold.split(50))  # Way too small

    def test_minimum_samples_accepted(self) -> None:
        # 5 folds, 10 samples each = 50, plus gaps
        kfold = PurgedKFold(n_splits=5, purge_pct=0.01, embargo_pct=0.01)
        splits = list(kfold.split(100))
        assert len(splits) == 5

    def test_uneven_fold_sizes(self) -> None:
        kfold = PurgedKFold(n_splits=3, purge_pct=0.0, embargo_pct=0.0)
        n_samples = 100  # Not divisible by 3

        splits = list(kfold.split(n_samples))
        all_test = []
        for _, test_idx in splits:
            all_test.extend(test_idx)

        assert sorted(all_test) == list(range(n_samples))


class TestPurgedKFoldNoLeakage:
    def test_train_before_test_has_purge(self) -> None:
        kfold = PurgedKFold(n_splits=5, purge_pct=0.02, embargo_pct=0.0)
        n_samples = 1000
        purge_len = int(n_samples * 0.02)

        for fold_idx, (train_idx, test_idx) in enumerate(kfold.split(n_samples)):
            if fold_idx == 0:
                continue  # First fold has no train before test

            test_start = min(test_idx)
            train_before = [t for t in train_idx if t < test_start]

            if train_before:
                max_train_before = max(train_before)
                # Gap should be at least purge_len
                assert test_start - max_train_before > purge_len, (
                    f"Fold {fold_idx}: insufficient purge gap"
                )

    def test_train_after_test_has_embargo(self) -> None:
        kfold = PurgedKFold(n_splits=5, purge_pct=0.0, embargo_pct=0.02)
        n_samples = 1000
        embargo_len = int(n_samples * 0.02)

        for fold_idx, (train_idx, test_idx) in enumerate(kfold.split(n_samples)):
            if fold_idx == kfold.n_splits - 1:
                continue  # Last fold has no train after test

            test_end = max(test_idx)
            train_after = [t for t in train_idx if t > test_end]

            if train_after:
                min_train_after = min(train_after)
                # Gap should be at least embargo_len
                assert min_train_after - test_end > embargo_len, (
                    f"Fold {fold_idx}: insufficient embargo gap"
                )


# --- CVConfig Tests ---


class TestCVConfig:
    def test_valid_defaults(self) -> None:
        config = CVConfig()
        assert config.n_splits == 5
        assert config.purge_pct == 0.01
        assert config.embargo_pct == 0.01

    def test_n_splits_one_raises(self) -> None:
        with pytest.raises(ValueError, match="n_splits must be >= 2"):
            CVConfig(n_splits=1)

    def test_invalid_purge_raises(self) -> None:
        with pytest.raises(ValueError, match="purge_pct must be in"):
            CVConfig(purge_pct=1.5)

    def test_invalid_embargo_raises(self) -> None:
        with pytest.raises(ValueError, match="embargo_pct must be in"):
            CVConfig(embargo_pct=-0.1)


# --- PurgedKFoldCV Tests ---


class MockBacktestRunner:
    def __init__(self, sharpes: list[float], returns: list[float]) -> None:
        self.sharpes = sharpes
        self.returns = returns
        self.call_count = 0

    def run(self, train_indices: list[int], test_indices: list[int]) -> FoldResult:
        idx = self.call_count
        self.call_count += 1
        return FoldResult(
            fold_index=idx,
            train_size=len(train_indices),
            test_size=len(test_indices),
            train_sharpe=self.sharpes[idx] + 0.5,  # IS higher than OOS
            test_sharpe=self.sharpes[idx],
            train_return=self.returns[idx] + 0.1,
            test_return=self.returns[idx],
        )


class TestPurgedKFoldCV:
    """Tests for PurgedKFoldCV runner."""

    def test_is_robust_true(self) -> None:
        """Strategy marked robust when mean > min and std < max."""
        config = CVConfig(n_splits=3, purge_pct=0.0, embargo_pct=0.0)
        cv = PurgedKFoldCV(config=config, min_oos_sharpe=0.5, max_oos_sharpe_std=1.0)
        # Mean = 1.0, Std = 0.0 -> 1.0 > 0.5 AND 0.0 < 1.0
        sharpes = [1.0, 1.0, 1.0]
        runner = MockBacktestRunner(sharpes=sharpes, returns=[0.1, 0.1, 0.1])

        result = cv.run(n_samples=90, runner=runner)

        assert result.is_robust is True

    def test_is_robust_false_low_mean(self) -> None:
        """Strategy not robust when mean OOS Sharpe below threshold."""
        config = CVConfig(n_splits=3, purge_pct=0.0, embargo_pct=0.0)
        cv = PurgedKFoldCV(config=config, min_oos_sharpe=0.5, max_oos_sharpe_std=1.0)
        sharpes = [0.3, 0.3, 0.3]  # Mean = 0.3 < 0.5
        runner = MockBacktestRunner(sharpes=sharpes, returns=[0.1, 0.1, 0.1])

        result = cv.run(n_samples=90, runner=runner)

        assert result.is_robust is False

    def test_is_robust_false_high_std(self) -> None:
        """Strategy not robust when std OOS Sharpe exceeds maximum."""
        config = CVConfig(n_splits=3, purge_pct=0.0, embargo_pct=0.0)
        cv = PurgedKFoldCV(config=config, min_oos_sharpe=0.5, max_oos_sharpe_std=1.0)
        # Mean = 1.2, Std ~= 1.44 -> 1.2 > 0.5 BUT 1.44 >= 1.0
        sharpes = [0.0, 0.8, 2.8]
        runner = MockBacktestRunner(sharpes=sharpes, returns=[0.1, 0.1, 0.1])

        result = cv.run(n_samples=90, runner=runner)

        assert result.is_robust is False

    def test_indicator_lookback_bars_propagated(self) -> None:
        """CVConfig.indicator_lookback_bars propagated to PurgedKFold."""
        config = CVConfig(n_splits=5, indicator_lookback_bars=77)
        cv = PurgedKFoldCV(config=config)
        assert cv._kfold.indicator_lookback_bars == 77


class TestPurgedKFoldCVEdgeCases:
    def test_negative_sharpes(self) -> None:
        config = CVConfig(n_splits=3, purge_pct=0.0, embargo_pct=0.0)
        cv = PurgedKFoldCV(config=config)
        sharpes = [-0.5, -0.3, -0.4]
        runner = MockBacktestRunner(sharpes=sharpes, returns=[-0.1, -0.05, -0.08])

        result = cv.run(n_samples=90, runner=runner)

        assert result.mean_oos_sharpe < 0
        assert result.is_robust is False

    def test_large_n_samples(self) -> None:
        splits = list(PurgedKFold(n_splits=10, purge_pct=0.01, embargo_pct=0.01).split(100000))

        assert len(splits) == 10
        total_test = sum(len(test) for _, test in splits)
        assert total_test == 100000

    def test_default_purge_clamps_for_short_4h_dataset(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Default purge_pct=0.01 on 2000-bar 4h dataset is clamped to 50.

        1% of 2000 = 20 bars, below the 50-bar floor, so the clamp kicks in
        and a warning is emitted. Without this, EMA-50+ indicators would
        leak across fold boundaries.
        """
        kfold = PurgedKFold(n_splits=5, purge_pct=0.01, embargo_pct=0.0)
        with caplog.at_level("WARNING", logger="vibe_quant.overfitting.purged_kfold"):
            splits = list(kfold.split(2000))
        assert len(splits) == 5
        assert any("clamping to 50" in rec.message for rec in caplog.records)


# --- Integration Tests ---


class TestPurgedKFoldIntegration:
    def test_full_workflow(self) -> None:
        config = CVConfig(n_splits=5, purge_pct=0.02, embargo_pct=0.02)

        cv = PurgedKFoldCV(config=config)

        runner = MockBacktestRunner(
            sharpes=[0.8, 0.7, 0.9, 0.6, 0.85],  # Decent OOS performance
            returns=[0.12, 0.10, 0.14, 0.08, 0.11],
        )

        result = cv.run(n_samples=1000, runner=runner)

        assert len(result.fold_results) == 5
        assert result.mean_oos_sharpe > 0

        for i, fold in enumerate(result.fold_results):
            assert fold.fold_index == i
            assert fold.train_size > 0
            assert fold.test_size > 0
