"""Tests for DSL parser and validator."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from vibe_quant.dsl import (
    ConditionParseError,
    DSLParseError,
    DSLValidationError,
    IndicatorConfig,
    Operand,
    Operator,
    StrategyDSL,
    extract_indicator_refs,
    parse_condition,
    parse_strategy,
    parse_strategy_string,
    validate_strategy_dict,
)

if TYPE_CHECKING:
    from pathlib import Path

    pass


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def minimal_strategy_yaml() -> str:
    """Minimal valid strategy YAML."""
    return """
name: test_strategy
timeframe: 5m
indicators:
  rsi:
    type: RSI
    period: 14
entry_conditions:
  long:
    - rsi < 30
stop_loss:
  type: fixed_pct
  percent: 2.0
take_profit:
  type: fixed_pct
  percent: 3.0
"""


@pytest.fixture
def full_strategy_yaml() -> str:
    """Full strategy YAML with all features."""
    return """
name: rsi_mean_reversion_mtf
description: "Enter on RSI extremes with EMA trend confirmation"
version: 1
timeframe: 5m
additional_timeframes:
  - 1h
  - 4h
indicators:
  rsi:
    type: RSI
    period: 14
    source: close
    timeframe: 5m
  rsi_1h:
    type: RSI
    period: 14
    timeframe: 1h
  ema_trend:
    type: EMA
    period: 50
    timeframe: 4h
  atr:
    type: ATR
    period: 14
entry_conditions:
  long:
    - rsi < 30
    - rsi_1h > 40
    - close > ema_trend
  short:
    - rsi > 70
    - rsi_1h < 60
    - close < ema_trend
exit_conditions:
  long:
    - rsi > 50
  short:
    - rsi < 50
time_filters:
  allowed_sessions:
    - start: "08:00"
      end: "20:00"
      timezone: UTC
  blocked_days: []
  avoid_around_funding:
    enabled: true
    minutes_before: 5
    minutes_after: 5
stop_loss:
  type: atr_trailing
  atr_multiplier: 2.0
  indicator: atr
take_profit:
  type: fixed_pct
  percent: 3.0
sweep:
  rsi.period:
    - 7
    - 14
    - 21
  stop_loss.atr_multiplier:
    - 1.5
    - 2.0
    - 2.5
"""


def _minimal(**overrides: object) -> dict[str, object]:
    strategy: dict[str, object] = {
        "name": "test_strategy",
        "timeframe": "5m",
        "indicators": {"rsi": {"type": "RSI", "period": 14}},
        "entry_conditions": {"long": ["rsi < 30"]},
        "stop_loss": {"type": "fixed_pct", "percent": 2.0},
        "take_profit": {"type": "fixed_pct", "percent": 3.0},
    }
    strategy.update(overrides)
    return strategy


# =============================================================================
# Condition Parser Tests
# =============================================================================


class TestOperandParsing:
    @pytest.mark.parametrize(("raw", "value"), [("30", 30.0), ("3.5", 3.5)])
    def test_parse_numeric_literal(self, raw: str, value: float) -> None:
        op = Operand.parse(raw)
        assert op.value == value
        assert not op.is_indicator
        assert not op.is_price

    def test_parse_price_references(self) -> None:
        for price in ["close", "open", "high", "low", "volume"]:
            op = Operand.parse(price)
            assert op.is_price
            assert op.value == price

    def test_parse_indicator_reference(self) -> None:
        op = Operand.parse("rsi", valid_indicators=["rsi", "ema"])
        assert op.value == "rsi"
        assert op.is_indicator
        assert not op.is_price


class TestConditionParsing:
    def test_parse_less_than(self) -> None:
        cond = parse_condition("rsi < 30", ["rsi"])
        assert cond.left.value == "rsi"
        assert cond.operator == Operator.LT
        assert cond.right.value == 30.0
        assert cond.raw == "rsi < 30"

    def test_parse_greater_than(self) -> None:
        cond = parse_condition("rsi > 70", ["rsi"])
        assert cond.operator == Operator.GT

    def test_parse_greater_equal(self) -> None:
        cond = parse_condition("rsi >= 50", ["rsi"])
        assert cond.operator == Operator.GTE

    def test_parse_less_equal(self) -> None:
        cond = parse_condition("rsi <= 50", ["rsi"])
        assert cond.operator == Operator.LTE

    def test_parse_crosses_above(self) -> None:
        cond = parse_condition("ema_fast crosses_above ema_slow", ["ema_fast", "ema_slow"])
        assert cond.operator == Operator.CROSSES_ABOVE
        assert cond.left.value == "ema_fast"
        assert cond.right.value == "ema_slow"

    def test_parse_crosses_below(self) -> None:
        cond = parse_condition("ema_fast crosses_below ema_slow", ["ema_fast", "ema_slow"])
        assert cond.operator == Operator.CROSSES_BELOW

    def test_parse_between(self) -> None:
        cond = parse_condition("rsi between 30 70", ["rsi"])
        assert cond.operator == Operator.BETWEEN
        assert cond.left.value == "rsi"
        assert cond.right.value == 30.0
        assert cond.right2 is not None
        assert cond.right2.value == 70.0

    def test_parse_close_vs_indicator(self) -> None:
        cond = parse_condition("close > ema_trend", ["ema_trend"])
        assert cond.left.value == "close"
        assert cond.left.is_price
        assert cond.right.value == "ema_trend"
        assert cond.right.is_indicator

    def test_parse_indicator_vs_indicator(self) -> None:
        cond = parse_condition("ema_fast > ema_slow", ["ema_fast", "ema_slow"])
        assert cond.left.is_indicator
        assert cond.right.is_indicator

    def test_parse_with_whitespace(self) -> None:
        cond = parse_condition("  rsi   <   30  ", ["rsi"])
        assert cond.left.value == "rsi"
        assert cond.right.value == 30.0

    def test_parse_empty_string_raises(self) -> None:
        with pytest.raises(ConditionParseError, match="Empty condition string"):
            parse_condition("")

    def test_parse_invalid_format_raises(self) -> None:
        with pytest.raises(ConditionParseError, match="Invalid condition format"):
            parse_condition("rsi something 30", ["rsi"])

    def test_parse_unknown_indicator_raises(self) -> None:
        with pytest.raises(ConditionParseError, match="Unknown indicator 'unknown'"):
            parse_condition("unknown < 30", ["rsi"])

    def test_between_invalid_range_raises(self) -> None:
        with pytest.raises(ConditionParseError, match="BETWEEN requires low"):
            parse_condition("rsi between 70 30", ["rsi"])


class TestExtractIndicatorRefs:
    def test_extract_refs_from_conditions(self) -> None:
        conditions = ["rsi < 30", "close > ema_trend", "macd crosses_above signal"]
        refs = extract_indicator_refs(conditions)
        assert "rsi" in refs
        assert "ema_trend" in refs
        assert "macd" in refs
        assert "signal" in refs
        assert "close" not in refs  # Price ref, not indicator


# =============================================================================
# Schema Tests
# =============================================================================


class TestIndicatorConfig:
    def test_indicator_type_normalized(self) -> None:
        config = IndicatorConfig(type="rsi", period=14)
        assert config.type == "RSI"

    def test_source_normalized(self) -> None:
        config = IndicatorConfig(type="RSI", period=14, source="CLOSE")
        assert config.source == "close"

    def test_invalid_indicator_type_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid indicator type"):
            IndicatorConfig(type="INVALID", period=14)

    @pytest.mark.parametrize(
        ("kind", "params"),
        [
            ("SQUEEZE_RATIO", {"length": 0}),
            ("SQUEEZE_MOM", {"length": -3}),
            ("ICHIMOKU", {"kijun": 0}),
        ],
    )
    def test_window_length_below_one_refused_at_save(
        self, kind: str, params: dict[str, int]
    ) -> None:
        """pandas-ta-classic 0.9 raises on length <= 0 mid-run; the DSL refuses it first."""
        with pytest.raises(ValueError, match="window lengths must be >= 1"):
            IndicatorConfig(type=kind, **params)

    def test_invalid_source_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid source"):
            IndicatorConfig(type="RSI", period=14, source="invalid")

    def test_invalid_timeframe_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid timeframe"):
            IndicatorConfig(type="RSI", period=14, timeframe="2m")

    def test_macd_defaults(self) -> None:
        config = IndicatorConfig(type="MACD")
        assert config.fast_period == 12
        assert config.slow_period == 26
        assert config.signal_period == 9

    def test_bbands_defaults(self) -> None:
        config = IndicatorConfig(type="BBANDS")
        assert config.period == 20
        assert config.std_dev == 2.0


class TestPluginParams:
    """Plugin indicators can declare extra params via spec.param_schema.

    IndicatorConfig uses ``extra='allow'`` + a model_validator that checks
    extras against the registered spec. Verifies builtins still reject
    unknown fields (spec.param_schema gates this per-type).
    """

    @pytest.fixture
    def dummy_plugin(self):
        from vibe_quant.dsl.indicators import IndicatorSpec, indicator_registry

        spec = IndicatorSpec(
            name="DUMMYPLUGIN",
            nt_class=None,
            pandas_ta_func=None,
            default_params={"period": 14, "alpha": 0.5},
            param_schema={"period": int, "alpha": float},
            compute_fn=lambda df, params: df["close"],
        )
        indicator_registry.register_spec(spec)
        try:
            yield spec
        finally:
            indicator_registry._indicators.pop("DUMMYPLUGIN", None)

    def test_plugin_int_coerced_to_float(self, dummy_plugin) -> None:
        cfg = IndicatorConfig(type="DUMMYPLUGIN", period=14, alpha=1)
        assert cfg.alpha == 1.0
        assert isinstance(cfg.model_extra["alpha"], float)

    def test_plugin_unknown_param_rejected(self, dummy_plugin) -> None:
        with pytest.raises(ValueError, match="unknown param 'foo'"):
            IndicatorConfig(type="DUMMYPLUGIN", period=14, alpha=0.7, foo=1)

    def test_plugin_wrong_type_rejected(self, dummy_plugin) -> None:
        with pytest.raises(ValueError, match="expected float"):
            IndicatorConfig(type="DUMMYPLUGIN", period=14, alpha="bad")

    def test_builtin_rejects_extras_not_in_schema(self) -> None:
        # RSI's param_schema is {"period": int}; unknown extras still rejected.
        with pytest.raises(ValueError, match="unknown param 'alpha'"):
            IndicatorConfig(type="RSI", period=14, alpha=0.5)


class TestStrategyDSL:
    def test_strategy_name_validation(self) -> None:
        data = _minimal(name="Invalid Name")  # Has space and capital
        with pytest.raises(ValueError):
            StrategyDSL.model_validate(data)

    def test_invalid_primary_timeframe_raises(self) -> None:
        data = _minimal(timeframe="2m")  # Invalid
        with pytest.raises(ValueError, match="Invalid timeframe"):
            StrategyDSL.model_validate(data)

    def test_indicator_timeframe_must_be_available(self) -> None:
        data = _minimal(indicators={"rsi": {"type": "RSI", "period": 14, "timeframe": "1h"}})
        with pytest.raises(ValueError, match="not in primary timeframe or additional_timeframes"):
            StrategyDSL.model_validate(data)

    def test_stop_loss_indicator_must_exist(self) -> None:
        data = _minimal(
            stop_loss={"type": "atr_trailing", "atr_multiplier": 2.0, "indicator": "atr"}
        )
        with pytest.raises(ValueError, match="stop_loss references indicator 'atr'"):
            StrategyDSL.model_validate(data)

    def test_entry_conditions_required(self) -> None:
        data = _minimal(entry_conditions={"long": [], "short": []})
        with pytest.raises(ValueError, match="at least one long or short condition"):
            StrategyDSL.model_validate(data)

    def test_get_all_timeframes(self) -> None:
        data = _minimal(additional_timeframes=["1h", "4h"])
        strategy = StrategyDSL.model_validate(data)
        assert strategy.get_all_timeframes() == {"5m", "1h", "4h"}


# =============================================================================
# Parser Tests
# =============================================================================


class TestParseStrategyString:
    def test_parse_minimal_strategy(self, minimal_strategy_yaml: str) -> None:
        strategy = parse_strategy_string(minimal_strategy_yaml)
        assert strategy.name == "test_strategy"
        assert strategy.timeframe == "5m"
        assert "rsi" in strategy.indicators

    def test_parse_full_strategy(self, full_strategy_yaml: str) -> None:
        strategy = parse_strategy_string(full_strategy_yaml)
        assert strategy.name == "rsi_mean_reversion_mtf"
        assert strategy.timeframe == "5m"
        assert set(strategy.additional_timeframes) == {"1h", "4h"}
        assert len(strategy.indicators) == 4
        assert len(strategy.entry_conditions.long) == 3
        assert len(strategy.entry_conditions.short) == 3
        assert strategy.stop_loss.type == "atr_trailing"
        assert strategy.time_filters.avoid_around_funding.enabled

    def test_parse_invalid_yaml_syntax(self) -> None:
        invalid_yaml = """
name: test
indicators:
  rsi: [invalid
"""
        with pytest.raises(DSLParseError, match="Invalid YAML syntax"):
            parse_strategy_string(invalid_yaml)

    def test_parse_empty_yaml(self) -> None:
        with pytest.raises(DSLParseError, match="Empty YAML document"):
            parse_strategy_string("")

    def test_parse_non_dict_yaml(self) -> None:
        with pytest.raises(DSLParseError, match="Expected YAML mapping"):
            parse_strategy_string("- item1\n- item2")

    def test_parse_invalid_schema(self, minimal_strategy_yaml: str) -> None:
        invalid_yaml = minimal_strategy_yaml.replace("timeframe: 5m", "timeframe: invalid_tf")
        with pytest.raises(DSLValidationError, match="Strategy validation failed"):
            parse_strategy_string(invalid_yaml)

    def test_parse_undefined_indicator_in_condition(self, minimal_strategy_yaml: str) -> None:
        yaml_content = minimal_strategy_yaml.replace("rsi < 30", "undefined_indicator < 30")
        with pytest.raises(DSLValidationError, match="Condition validation failed"):
            parse_strategy_string(yaml_content)


class TestParseStrategyFile:
    def test_parse_nonexistent_file(self) -> None:
        with pytest.raises(FileNotFoundError):
            parse_strategy("/nonexistent/path.yaml")

    def test_parse_strategy_from_file(self, tmp_path: Path, minimal_strategy_yaml: str) -> None:
        yaml_file = tmp_path / "strategy.yaml"
        yaml_file.write_text(minimal_strategy_yaml)

        strategy = parse_strategy(yaml_file)
        assert strategy.name == "test_strategy"


class TestValidateStrategyDict:
    def test_validate_from_dict(self) -> None:
        strategy = validate_strategy_dict(_minimal())
        assert strategy.name == "test_strategy"

    def test_validate_invalid_dict(self) -> None:
        with pytest.raises(DSLValidationError):
            validate_strategy_dict({"name": "test"})  # Missing required fields


# =============================================================================
# Time Filter Tests
# =============================================================================


class TestTimeFilterValidation:
    def test_valid_session_config(self, minimal_strategy_yaml: str) -> None:
        yaml_content = (
            minimal_strategy_yaml
            + """
time_filters:
  allowed_sessions:
    - start: "08:00"
      end: "20:00"
      timezone: UTC
"""
        )
        strategy = parse_strategy_string(yaml_content)
        assert len(strategy.time_filters.allowed_sessions) == 1
        assert strategy.time_filters.allowed_sessions[0].start == "08:00"

    def test_invalid_session_time_format(self, minimal_strategy_yaml: str) -> None:
        yaml_content = (
            minimal_strategy_yaml
            + """
time_filters:
  allowed_sessions:
    - start: "8:00"
      end: "20:00"
"""
        )
        with pytest.raises(DSLValidationError):
            parse_strategy_string(yaml_content)

    def test_invalid_blocked_day(self, minimal_strategy_yaml: str) -> None:
        yaml_content = (
            minimal_strategy_yaml
            + """
time_filters:
  blocked_days:
    - Funday
"""
        )
        with pytest.raises(DSLValidationError, match="Invalid day"):
            parse_strategy_string(yaml_content)


# =============================================================================
# Sweep Parameter Tests
# =============================================================================


class TestSweepValidation:
    def test_valid_sweep_parameters(self, full_strategy_yaml: str) -> None:
        strategy = parse_strategy_string(full_strategy_yaml)
        assert "rsi.period" in strategy.sweep
        assert strategy.sweep["rsi.period"] == [7, 14, 21]

    def test_empty_sweep_values(self, minimal_strategy_yaml: str) -> None:
        yaml_content = (
            minimal_strategy_yaml
            + """
sweep:
  rsi.period: []
"""
        )
        with pytest.raises(DSLValidationError, match="Empty sweep range"):
            parse_strategy_string(yaml_content)
