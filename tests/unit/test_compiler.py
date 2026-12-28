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
    return StrategyCompiler()


# =============================================================================
# Compile to Source Tests
# =============================================================================


class TestConditionCodeGeneration:
    def test_compile_between_conditions(
        self, compiler: StrategyCompiler, between_strategy_yaml: str
    ) -> None:
        dsl = parse_strategy_string(between_strategy_yaml)
        source = compiler.compile(dsl)

        compile(source, "<generated>", "exec")
        assert (
            'self.config.rsi_30_0_threshold <= self._get_indicator_value("rsi") <= 50.0' in source
        )


class TestCompileToModule:
    def test_compile_to_module_strategy_has_required_methods(
        self, compiler: StrategyCompiler, minimal_strategy_yaml: str
    ) -> None:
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
        dsl = parse_strategy_string(minimal_strategy_yaml)
        monkeypatch.setattr(
            compiler,
            "compile",
            lambda _dsl: "import subprocess\nx = 1\n",
        )

        with pytest.raises(CompilerError, match="Disallowed import"):
            compiler.compile_to_module(dsl)

    def test_compile_to_module_parses_generated_source_once(
        self,
        compiler: StrategyCompiler,
        minimal_strategy_yaml: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The generated text is parsed once: the validated AST is compiled, not the text again."""
        import ast
        import builtins

        compiled: list[object] = []
        real_compile = builtins.compile

        def counting(source, filename, mode, *a, **k):  # type: ignore[no-untyped-def]
            compiled.append(source)
            return real_compile(source, filename, mode, *a, **k)

        monkeypatch.setattr(builtins, "compile", counting)
        dsl = parse_strategy_string(minimal_strategy_yaml)
        module = compiler.compile_to_module(dsl)

        assert module.TestMinimalConfig is not None
        generated = [
            c for c in compiled if isinstance(c, str) and c.startswith('"""Auto-generated')
        ]
        trees = [c for c in compiled if isinstance(c, ast.AST)]
        assert len(generated) == 1  # ast.parse compiled the text; exec must not parse it again
        assert len(trees) == 1

    def test_compile_to_module_syntax_error_text_and_class(
        self,
        compiler: StrategyCompiler,
        minimal_strategy_yaml: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A generated syntax error still surfaces as the AST-parse CompilerError."""
        dsl = parse_strategy_string(minimal_strategy_yaml)
        monkeypatch.setattr(compiler, "compile", lambda _dsl: "def broken(:\n")

        with pytest.raises(CompilerError, match="Generated source failed AST parse"):
            compiler.compile_to_module(dsl)

    def test_compile_to_module_exec_failure_text_and_class(
        self,
        compiler: StrategyCompiler,
        minimal_strategy_yaml: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A runtime error in the generated module still surfaces as the execute CompilerError."""
        import sys

        from vibe_quant.dsl.compiler import generated_module_name

        dsl = parse_strategy_string(minimal_strategy_yaml)
        bad = "raise ValueError('boom')\n"
        monkeypatch.setattr(compiler, "compile", lambda _dsl: bad)

        with pytest.raises(CompilerError, match="Failed to execute compiled strategy: boom"):
            compiler.compile_to_module(dsl)
        assert generated_module_name(dsl.name, bad) not in sys.modules


class TestEdgeCases:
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
    def test_compiled_module_can_instantiate_config(
        self, compiler: StrategyCompiler, minimal_strategy_yaml: str
    ) -> None:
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
        assert "stop_loss_long_percent: float = 1.09" in source
        assert "stop_loss_short_percent: float = 8.29" in source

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
        assert "take_profit_long_percent: float = 17.13" in source
        assert "take_profit_short_percent: float = 13.06" in source
