"""Tests for DSL-to-NautilusTrader compiler."""

from __future__ import annotations

import pytest

from vibe_quant.dsl import (
    StrategyCompiler,
    parse_strategy_string,
)
from vibe_quant.dsl.compiler import CompilerError

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def minimal_strategy_yaml() -> str:
    """Minimal valid strategy YAML."""
    return """
name: test_minimal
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
def between_strategy_yaml() -> str:
    """Strategy with BETWEEN condition."""
    return """
name: between_strategy
timeframe: 5m
indicators:
  rsi:
    type: RSI
    period: 14
entry_conditions:
  long:
    - rsi between 30 50
stop_loss:
  type: fixed_pct
  percent: 2.0
take_profit:
  type: fixed_pct
  percent: 3.0
"""


@pytest.fixture
def compiler() -> StrategyCompiler:
    """Create a StrategyCompiler instance."""
    return StrategyCompiler()


# =============================================================================
# Compile to Source Tests
# =============================================================================


class TestConditionCodeGeneration:
    """Tests for condition code generation."""

    def test_compile_between_conditions(
        self, compiler: StrategyCompiler, between_strategy_yaml: str
    ) -> None:
        """BETWEEN conditions should generate correct code."""
        dsl = parse_strategy_string(between_strategy_yaml)
        source = compiler.compile(dsl)

        compile(source, "<generated>", "exec")
        # Should have range check
        assert "30" in source
        assert "50" in source


class TestCompileToModule:
    """Tests for compile_to_module."""

    def test_compile_to_module_strategy_has_required_methods(
        self, compiler: StrategyCompiler, minimal_strategy_yaml: str
    ) -> None:
        """Strategy class should have required methods."""
        dsl = parse_strategy_string(minimal_strategy_yaml)
        module = compiler.compile_to_module(dsl)

        strategy_cls = module.TestMinimalStrategy
        assert hasattr(strategy_cls, "on_start")
        assert hasattr(strategy_cls, "on_bar")

    def test_compile_to_module_rejects_unsafe_calls(
        self,
        compiler: StrategyCompiler,
        minimal_strategy_yaml: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """AST validation should block unsafe runtime calls in generated code."""
        dsl = parse_strategy_string(minimal_strategy_yaml)
        monkeypatch.setattr(
            compiler,
            "compile",
            lambda _dsl: "def _bad():\n    exec('print(1)')\n",
        )

        with pytest.raises(CompilerError, match="Unsafe call"):
            compiler.compile_to_module(dsl)

    def test_compile_to_module_rejects_disallowed_imports(
        self,
        compiler: StrategyCompiler,
        minimal_strategy_yaml: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """AST validation should block non-whitelisted imports."""
        dsl = parse_strategy_string(minimal_strategy_yaml)
        monkeypatch.setattr(
            compiler,
            "compile",
            lambda _dsl: "import subprocess\nx = 1\n",
        )

        with pytest.raises(CompilerError, match="Disallowed import"):
            compiler.compile_to_module(dsl)


class TestEdgeCases:
    """Tests for edge cases."""

    def test_macd_signal_forces_pandas_ta_fallback(self, compiler: StrategyCompiler) -> None:
        """MACD with .signal/.histogram conditions must use pandas-ta, not NT.

        NT MACD only exposes .value (MACD line). When signal/histogram
        are referenced, compiler must switch to pandas-ta and generate
        proper multi-output extraction (macd, signal, histogram).
        """
        yaml_content = """
name: macd_signal_strategy
timeframe: 5m
indicators:
  macd:
    type: MACD
    fast_period: 12
    slow_period: 26
    signal_period: 9
entry_conditions:
  long:
    - macd.signal > 0
  short:
    - macd.histogram < 0
stop_loss:
  type: fixed_pct
  percent: 2.0
take_profit:
  type: fixed_pct
  percent: 3.0
"""
        dsl = parse_strategy_string(yaml_content)
        source = compiler.compile(dsl)

        compile(source, "<generated>", "exec")
        # Must use compute_fn path (compute_macd), not NT MACD class
        assert "compute_macd(" in source
        assert "from vibe_quant.dsl.compute_builtins import compute_macd" in source
        # Must extract all 3 sub-outputs into _pta_values via the generic
        # multi-output dispatcher (emits ``self._pta_values["macd_" + _k]``).
        assert '"macd_" + _k' in source
        # Must NOT instantiate NT MACD
        assert "MovingAverageConvergenceDivergence(" not in source


# =============================================================================
# Integration Tests
# =============================================================================


class TestCompiledModuleImports:
    """Tests that verify compiled modules can import."""

    def test_compiled_module_can_instantiate_config(
        self, compiler: StrategyCompiler, minimal_strategy_yaml: str
    ) -> None:
        """Should be able to instantiate config from compiled module."""
        dsl = parse_strategy_string(minimal_strategy_yaml)
        module = compiler.compile_to_module(dsl)

        # Create config instance
        config = module.TestMinimalConfig(instrument_id="BTCUSDT.BINANCE")
        assert config.instrument_id == "BTCUSDT.BINANCE"
        assert config.rsi_period == 14


class TestPerDirectionSLTPCompiler:
    def test_per_direction_sl_emits_config_attrs(self) -> None:
        """Compiler should emit stop_loss_long_* attrs when per-direction SL is set."""
        from vibe_quant.dsl.compiler import StrategyCompiler
        from vibe_quant.dsl.schema import StrategyDSL

        dsl = StrategyDSL(
            name="test_per_dir",
            timeframe="5m",
            indicators={"rsi": {"type": "RSI", "period": 14}},
            entry_conditions={"long": ["rsi > 50"]},
            stop_loss={"type": "fixed_pct", "percent": 2.0},
            take_profit={"type": "fixed_pct", "percent": 4.0},
            stop_loss_long={"type": "fixed_pct", "percent": 1.09},
            stop_loss_short={"type": "fixed_pct", "percent": 8.29},
        )
        compiler = StrategyCompiler()
        source = compiler.compile(dsl)
        assert "stop_loss_long_type" in source
        assert "stop_loss_long_percent" in source
        assert "1.09" in source
        assert "stop_loss_short_type" in source
        assert "8.29" in source

    def test_per_direction_tp_emits_config_attrs(self) -> None:
        from vibe_quant.dsl.compiler import StrategyCompiler
        from vibe_quant.dsl.schema import StrategyDSL

        dsl = StrategyDSL(
            name="test_per_dir_tp",
            timeframe="5m",
            indicators={"rsi": {"type": "RSI", "period": 14}},
            entry_conditions={"long": ["rsi > 50"]},
            stop_loss={"type": "fixed_pct", "percent": 2.0},
            take_profit={"type": "fixed_pct", "percent": 4.0},
            take_profit_long={"type": "fixed_pct", "percent": 17.13},
            take_profit_short={"type": "fixed_pct", "percent": 13.06},
        )
        compiler = StrategyCompiler()
        source = compiler.compile(dsl)
        assert "take_profit_long_type" in source
        assert "17.13" in source
        assert "take_profit_short_type" in source
        assert "13.06" in source
