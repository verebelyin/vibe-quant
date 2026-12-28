"""Tests for DSL/compiler bug fixes."""

from __future__ import annotations

import pytest

from vibe_quant.dsl import StrategyCompiler, parse_strategy_string
from vibe_quant.dsl.indicators import indicator_registry

_VOLSMA_YAML = """
name: volsma_test
timeframe: 5m
indicators:
  volsma:
    type: VOLSMA
    period: 20
entry_conditions:
  long:
    - volsma > 0
stop_loss:
  type: fixed_pct
  percent: 2.0
take_profit:
  type: fixed_pct
  percent: 3.0
"""

# =============================================================================
# Bug 1: TEMA nt_class=None (regression: vibe-quant-nhy7)
# =============================================================================


class TestTemaFallback:
    """TEMA should use pandas-ta fallback, not generate None placeholder."""

    def test_tema_has_pandas_ta_func(self) -> None:
        spec = indicator_registry.get("TEMA")
        assert spec is not None
        assert spec.pandas_ta_func == "tema"

    def test_willr_strategy_compiles_with_pandas_ta(self) -> None:
        yaml_content = """
name: willr_test
timeframe: 5m
indicators:
  willr:
    type: WILLR
    period: 14
entry_conditions:
  long:
    - willr < -80
stop_loss:
  type: fixed_pct
  percent: 2.0
take_profit:
  type: fixed_pct
  percent: 3.0
"""
        dsl = parse_strategy_string(yaml_content)
        compiler = StrategyCompiler()
        source = compiler.compile(dsl)
        compile(source, "<generated>", "exec")
        assert "compute_willr(" in source
        assert "from vibe_quant.dsl.compute_builtins import compute_willr" in source
        assert '_pta_values.get("willr"' in source

    def test_ichimoku_strategy_compiles_with_multi_output(self) -> None:
        yaml_content = """
name: ichi_test
timeframe: 5m
indicators:
  ichimoku:
    type: ICHIMOKU
entry_conditions:
  long:
    - ichimoku.conversion > ichimoku.base
stop_loss:
  type: fixed_pct
  percent: 2.0
take_profit:
  type: fixed_pct
  percent: 3.0
"""
        dsl = parse_strategy_string(yaml_content)
        compiler = StrategyCompiler()
        source = compiler.compile(dsl)
        compile(source, "<generated>", "exec")
        assert "compute_ichimoku(" in source
        assert "from vibe_quant.dsl.compute_builtins import compute_ichimoku" in source
        # Multi-output extraction emits the generic dispatcher; the sub-output
        # keys land in _pta_values via ``"ichimoku_" + _k`` at runtime.
        assert '"ichimoku_" + _k' in source
        # Readiness check still pins specific sub-output keys.
        assert '"ichimoku_conversion" not in self._pta_values' in source
        assert '"ichimoku_base" not in self._pta_values' in source

    def test_volsma_uses_volume_series(self) -> None:
        dsl = parse_strategy_string(_VOLSMA_YAML)
        compiler = StrategyCompiler()
        source = compiler.compile(dsl)
        compile(source, "<generated>", "exec")
        # The OHLCV DataFrame the compute_fn receives is built by PtaBuffer from
        # the fed bar, so volume must be passed through on append.
        assert "self._pta_bufs[tf].append(" in source
        assert "float(bar.volume)" in source
        # VOLSMA routes through compute_volsma (applies SMA to the volume
        # column internally) instead of calling ta.sma directly.
        assert "compute_volsma(" in source


# =============================================================================
# Bug 3: Missing ICHIMOKU and VOLSMA (regression: vibe-quant-npzf)
# =============================================================================


class TestIchimokuVolsma:
    """ICHIMOKU and VOLSMA must exist in the registry.

    Post-P5 the schema validator queries ``indicator_registry`` directly,
    so "in schema" and "in registry" collapsed to a single check.
    """

    def test_ichimoku_in_registry(self) -> None:
        spec = indicator_registry.get("ICHIMOKU")
        assert spec is not None
        assert spec.pandas_ta_func == "ichimoku"
        assert spec.nt_class is None
        assert len(spec.output_names) > 1

    def test_volsma_in_registry(self) -> None:
        spec = indicator_registry.get("VOLSMA")
        assert spec is not None
        assert spec.pandas_ta_func == "sma"
        assert spec.nt_class is None
        assert spec.default_params == {"period": 20}

    def test_volsma_strategy_parses(self) -> None:
        strategy = parse_strategy_string(_VOLSMA_YAML)
        assert "volsma" in strategy.indicators
        assert strategy.indicators["volsma"].period == 20


# =============================================================================
# Bug 5: Interval parsing no 'd' suffix (regression: vibe-quant-o5k3)
# =============================================================================


class TestIntervalParsing:
    """_interval_to_minutes should handle m, h, d suffixes."""

    def test_minutes_suffix(self) -> None:
        """'5m' -> 5 minutes."""
        from vibe_quant.data.ingest import _interval_to_minutes

        assert _interval_to_minutes("5m") == 5
        assert _interval_to_minutes("15m") == 15
        assert _interval_to_minutes("1m") == 1

    def test_hours_suffix(self) -> None:
        """'1h' -> 60, '4h' -> 240."""
        from vibe_quant.data.ingest import _interval_to_minutes

        assert _interval_to_minutes("1h") == 60
        assert _interval_to_minutes("4h") == 240

    def test_days_suffix(self) -> None:
        """'1d' -> 1440."""
        from vibe_quant.data.ingest import _interval_to_minutes

        assert _interval_to_minutes("1d") == 1440
        assert _interval_to_minutes("7d") == 7 * 1440

    def test_invalid_suffix_raises(self) -> None:
        from vibe_quant.data.ingest import _interval_to_minutes

        with pytest.raises(ValueError, match="Unrecognized interval format"):
            _interval_to_minutes("1w")

    def test_case_insensitive(self) -> None:
        """Should handle uppercase suffixes."""
        from vibe_quant.data.ingest import _interval_to_minutes

        assert _interval_to_minutes("1D") == 1440
        assert _interval_to_minutes("4H") == 240
        assert _interval_to_minutes("5M") == 5
