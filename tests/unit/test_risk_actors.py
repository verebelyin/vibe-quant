"""Tests for risk management actors and configurations."""

from __future__ import annotations

from decimal import Decimal

import pytest

from vibe_quant.risk.actors import (
    RiskEvent,
    RiskState,
)
from vibe_quant.risk.config import (
    PortfolioRiskConfig,
    StrategyRiskConfig,
    create_default_portfolio_risk_config,
    create_default_strategy_risk_config,
)


class TestStrategyRiskConfig:
    """Tests for StrategyRiskConfig dataclass."""

    def test_default_values(self) -> None:
        """Should have sensible defaults."""
        config = StrategyRiskConfig()
        assert config.max_drawdown_pct == Decimal("0.15")
        assert config.max_daily_loss_pct == Decimal("0.02")
        assert config.max_consecutive_losses == 10
        assert config.max_position_count == 5
        assert config.drawdown_scale_pct == Decimal("0.10")
        assert config.cooldown_after_halt_hours == 24

    def test_invalid_drawdown_scale_exceeds_halt(self) -> None:
        """drawdown_scale_pct must be < max_drawdown_pct."""
        with pytest.raises(ValueError, match="drawdown_scale_pct must be < max_drawdown_pct"):
            StrategyRiskConfig(
                max_drawdown_pct=Decimal("0.15"),
                drawdown_scale_pct=Decimal("0.15"),
            )

    def test_invalid_cooldown_negative(self) -> None:
        """cooldown_after_halt_hours must be >= 0."""
        with pytest.raises(ValueError, match="cooldown_after_halt_hours must be >= 0"):
            StrategyRiskConfig(cooldown_after_halt_hours=-1)

    def test_invalid_drawdown_zero(self) -> None:
        """Should reject zero drawdown."""
        with pytest.raises(ValueError, match="max_drawdown_pct must be positive"):
            StrategyRiskConfig(max_drawdown_pct=Decimal("0"))

    def test_invalid_drawdown_negative(self) -> None:
        """Should reject negative drawdown."""
        with pytest.raises(ValueError, match="max_drawdown_pct must be positive"):
            StrategyRiskConfig(max_drawdown_pct=Decimal("-0.1"))

    def test_invalid_drawdown_over_100(self) -> None:
        """Should reject drawdown over 100%."""
        with pytest.raises(ValueError, match="max_drawdown_pct must be <= 1"):
            StrategyRiskConfig(max_drawdown_pct=Decimal("1.5"))

    def test_invalid_daily_loss_zero(self) -> None:
        """Should reject zero daily loss."""
        with pytest.raises(ValueError, match="max_daily_loss_pct must be positive"):
            StrategyRiskConfig(max_daily_loss_pct=Decimal("0"))

    def test_invalid_daily_loss_over_100(self) -> None:
        """Should reject daily loss over 100%."""
        with pytest.raises(ValueError, match="max_daily_loss_pct must be <= 1"):
            StrategyRiskConfig(max_daily_loss_pct=Decimal("1.1"))

    def test_invalid_consecutive_losses_zero(self) -> None:
        """Should reject zero consecutive losses."""
        with pytest.raises(ValueError, match="max_consecutive_losses must be >= 1"):
            StrategyRiskConfig(max_consecutive_losses=0)

    def test_invalid_position_count_zero(self) -> None:
        """Should reject zero position count."""
        with pytest.raises(ValueError, match="max_position_count must be >= 1"):
            StrategyRiskConfig(max_position_count=0)


class TestPortfolioRiskConfig:
    """Tests for PortfolioRiskConfig dataclass."""

    def test_default_values(self) -> None:
        """Should have sensible defaults."""
        config = PortfolioRiskConfig()
        assert config.max_portfolio_drawdown_pct == Decimal("0.20")
        assert config.max_total_exposure_pct == Decimal("0.50")
        assert config.max_single_instrument_pct == Decimal("0.30")
        assert config.max_portfolio_heat_pct == Decimal("0.06")

    def test_invalid_portfolio_heat_zero(self) -> None:
        """Should reject zero portfolio heat."""
        with pytest.raises(ValueError, match="max_portfolio_heat_pct must be positive"):
            PortfolioRiskConfig(max_portfolio_heat_pct=Decimal("0"))

    def test_invalid_portfolio_heat_over_100(self) -> None:
        """Should reject portfolio heat over 100%."""
        with pytest.raises(ValueError, match="max_portfolio_heat_pct must be <= 1"):
            PortfolioRiskConfig(max_portfolio_heat_pct=Decimal("1.5"))

    def test_invalid_portfolio_drawdown_zero(self) -> None:
        """Should reject zero portfolio drawdown."""
        with pytest.raises(ValueError, match="max_portfolio_drawdown_pct must be positive"):
            PortfolioRiskConfig(max_portfolio_drawdown_pct=Decimal("0"))

    def test_invalid_portfolio_drawdown_over_100(self) -> None:
        """Should reject portfolio drawdown over 100%."""
        with pytest.raises(ValueError, match="max_portfolio_drawdown_pct must be <= 1"):
            PortfolioRiskConfig(max_portfolio_drawdown_pct=Decimal("1.2"))

    def test_invalid_total_exposure_zero(self) -> None:
        """Should reject zero total exposure."""
        with pytest.raises(ValueError, match="max_total_exposure_pct must be positive"):
            PortfolioRiskConfig(max_total_exposure_pct=Decimal("0"))

    def test_invalid_instrument_pct_zero(self) -> None:
        """Should reject zero single instrument percentage."""
        with pytest.raises(ValueError, match="max_single_instrument_pct must be positive"):
            PortfolioRiskConfig(max_single_instrument_pct=Decimal("0"))

    def test_invalid_instrument_pct_over_100(self) -> None:
        """Should reject single instrument percentage over 100%."""
        with pytest.raises(ValueError, match="max_single_instrument_pct must be <= 1"):
            PortfolioRiskConfig(max_single_instrument_pct=Decimal("1.5"))


@pytest.mark.parametrize(
    ("config", "limit"),
    [
        (StrategyRiskConfig, "drawdown_scale_pct"),
        (PortfolioRiskConfig, "max_portfolio_heat_pct"),
    ],
)
def test_an_optional_limit_can_be_switched_off(config: type, limit: str) -> None:
    """``None`` disables the limit; the range checks must not reject it."""
    assert getattr(config(**{limit: None}), limit) is None


class TestDefaultConfigFactories:
    """Tests for default config factory functions."""

    def test_create_default_strategy_risk_config(self) -> None:
        """Should create valid default strategy config."""
        config = create_default_strategy_risk_config()
        assert isinstance(config, StrategyRiskConfig)
        assert config.max_drawdown_pct == Decimal("0.15")
        assert config.max_daily_loss_pct == Decimal("0.02")
        assert config.max_consecutive_losses == 10
        assert config.max_position_count == 5
        assert config.drawdown_scale_pct == Decimal("0.10")
        assert config.cooldown_after_halt_hours == 24

    def test_create_default_portfolio_risk_config(self) -> None:
        """Should create valid default portfolio config."""
        config = create_default_portfolio_risk_config()
        assert isinstance(config, PortfolioRiskConfig)
        assert config.max_portfolio_drawdown_pct == Decimal("0.20")
        assert config.max_total_exposure_pct == Decimal("0.50")
        assert config.max_single_instrument_pct == Decimal("0.30")
        assert config.max_portfolio_heat_pct == Decimal("0.06")


class TestRiskState:
    """Tests for RiskState enum."""

    def test_string_conversion(self) -> None:
        """Should convert to/from string."""
        # RiskState(str, Enum) uses .value for string comparison
        assert RiskState.ACTIVE.value == "ACTIVE"
        assert RiskState("WARNING") == RiskState.WARNING
        assert RiskState("HALTED") == RiskState.HALTED
        assert RiskState("COOLDOWN") == RiskState.COOLDOWN


class TestRiskEvent:
    """Tests for RiskEvent dataclass."""

    def test_to_dict(self) -> None:
        """Should convert to dict for JSON logging."""
        event = RiskEvent(
            timestamp="2024-01-15T10:30:00Z",
            event_type="CIRCUIT_BREAKER",
            level="portfolio",
            strategy_id=None,
            metric="total_exposure",
            current_value="0.55",
            threshold="0.50",
            state="HALTED",
            message="Portfolio halted",
        )
        d = event.to_dict()
        assert d["ts"] == "2024-01-15T10:30:00Z"
        assert d["event"] == "CIRCUIT_BREAKER"
        assert d["level"] == "portfolio"
        assert d["strategy_id"] is None
        assert d["metric"] == "total_exposure"

        # ActorConfig is frozen by default
