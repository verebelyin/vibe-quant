"""Tests for vibe_quant.dsl.derived — computed-output helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vibe_quant.dsl.derived import (
    compute_bandwidth,
    compute_percent_b,
    compute_position,
)


def _band(upper: float, middle: float, lower: float) -> SimpleNamespace:
    """Build a duck-typed band object matching the NT indicator surface."""
    return SimpleNamespace(upper=upper, middle=middle, lower=lower)


class TestComputePercentB:
    """Golden-value coverage for Bollinger %B."""

    def test_close_above_upper_overshoots(self) -> None:
        band = _band(upper=110.0, middle=100.0, lower=90.0)
        # 120 is 150% of the way from lower (90) to upper (110)
        assert compute_percent_b(band, 120.0) == pytest.approx(1.5)

    def test_close_below_lower_undershoots(self) -> None:
        band = _band(upper=110.0, middle=100.0, lower=90.0)
        # 80 is -50% of the way from lower (90) to upper (110)
        assert compute_percent_b(band, 80.0) == pytest.approx(-0.5)

    def test_zero_range_returns_neutral_half(self) -> None:
        band = _band(upper=100.0, middle=100.0, lower=100.0)
        assert compute_percent_b(band, 100.0) == 0.5

    def test_asymmetric_band(self) -> None:
        """Non-centered bands still compute correctly."""
        band = _band(upper=120.0, middle=100.0, lower=95.0)
        # close=100 → (100-95)/(120-95) = 5/25 = 0.2
        assert compute_percent_b(band, 100.0) == pytest.approx(0.2)


class TestComputeBandwidth:
    """Golden-value coverage for Bollinger bandwidth."""

    def test_standard_bandwidth(self) -> None:
        band = _band(upper=110.0, middle=100.0, lower=90.0)
        # (110 - 90) / 100 = 0.2
        assert compute_bandwidth(band, 100.0) == pytest.approx(0.2)

    def test_close_is_ignored(self) -> None:
        """Bandwidth does not depend on close price."""
        band = _band(upper=110.0, middle=100.0, lower=90.0)
        assert compute_bandwidth(band, 0.0) == compute_bandwidth(band, 1000.0)

    def test_zero_middle_returns_zero(self) -> None:
        band = _band(upper=10.0, middle=0.0, lower=-10.0)
        assert compute_bandwidth(band, 0.0) == 0.0

    def test_negative_middle_returns_zero(self) -> None:
        """Safety fallback for degenerate input."""
        band = _band(upper=10.0, middle=-5.0, lower=-20.0)
        assert compute_bandwidth(band, 0.0) == 0.0


class TestComputePosition:
    """Golden-value coverage for Donchian position."""

    def test_close_above_upper_overshoots(self) -> None:
        band = _band(upper=120.0, middle=100.0, lower=80.0)
        assert compute_position(band, 140.0) == pytest.approx(1.5)

    def test_zero_range_returns_neutral_half(self) -> None:
        band = _band(upper=100.0, middle=100.0, lower=100.0)
        assert compute_position(band, 100.0) == 0.5
