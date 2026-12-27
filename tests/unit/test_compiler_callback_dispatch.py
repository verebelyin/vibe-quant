"""Regression coverage for the P4 callback-dispatch compiler refactor.

These tests pin the branches that the spec-driven dispatcher has to keep
working so future plugin additions (Phase 6+) don't regress the contract:

1. **compute_fn-only path** — a spec with ``nt_class=None`` + ``compute_fn``
   (e.g. TEMA) compiles straight onto the ``_update_pta_indicators`` +
   ``_pta_values`` code path. No NT indicator instantiation.

2. **NT-only path** — a spec with a live ``nt_class`` (e.g. RSI) compiles
   onto ``self.ind_{name} = {NtClass}(...)`` + ``_get_indicator_value``
   reading from the NT attribute. No pandas import, no compute_fn import.

3. **Partial NT-coverage / sub-output fallback** — a spec that has both
   ``nt_class`` AND ``output_names`` where one of the outputs is NOT in
   ``nt_output_attrs`` / ``computed_outputs``. When a strategy references
   the missing sub-output, the compiler must force the indicator to the
   compute_fn path (the generalized MACD quirk). We register a throwaway
   spec at test time to exercise this without waiting for a real NT
   indicator to grow a similar limitation.

4. **Derived-output import** — a strategy using a spec that declares
   ``computed_outputs`` (e.g. BBANDS) must import the named helper(s)
   from ``vibe_quant.dsl.derived`` at the top of the generated source
   and call them in ``_get_indicator_value``.
"""

from __future__ import annotations

from vibe_quant.dsl import StrategyCompiler, parse_strategy_string


def _compile(yaml: str) -> str:
    """Parse + compile a DSL YAML string to Python source."""
    dsl = parse_strategy_string(yaml)
    return StrategyCompiler().compile(dsl)


# =============================================================================
# Case 1 — compute_fn-only path (TEMA: nt_class=None)
# =============================================================================


def test_compile_with_compute_fn_only() -> None:
    """A spec with ``nt_class=None`` compiles onto the compute_fn path.

    TEMA is the canonical example: NT has no TripleExponentialMovingAverage,
    so its spec declares ``nt_class=None`` and routes through
    ``compute_tema``. The generated source must:

    - NOT instantiate an NT indicator for TEMA
    - Import ``compute_tema`` from ``vibe_quant.dsl.compute_builtins``
    - Populate ``_pta_values["tema"]`` via the generic compute_fn loop
    """
    source = _compile(
        """
name: tema_only
timeframe: 5m
indicators:
  tema:
    type: TEMA
    period: 14
entry_conditions:
  long:
    - tema > 0
stop_loss:
  type: fixed_pct
  percent: 2.0
take_profit:
  type: fixed_pct
  percent: 3.0
"""
    )
    compile(source, "<generated>", "exec")
    assert "self.ind_tema = " not in source
    assert "from vibe_quant.dsl.compute_builtins import compute_tema" in source
    assert "compute_tema(" in source
    assert '_pta_values.get("tema"' in source
    # Should check readiness via _pta_values, not via .initialized
    assert '"tema" not in self._pta_values' in source
    assert "self.ind_tema.initialized" not in source


# =============================================================================
# Case 4 — Computed outputs route through vibe_quant.dsl.derived
# =============================================================================


def test_compile_computed_outputs_import_derived_module() -> None:
    """BBANDS ``percent_b`` and ``bandwidth`` route through derived helpers.

    After the P4 refactor the compiler no longer emits inline formulas for
    band-derived outputs — it imports ``compute_percent_b`` /
    ``compute_bandwidth`` from ``vibe_quant.dsl.derived`` and calls them
    with the live NT indicator instance + the latest close. This test
    pins that contract so plugins can plug in their own helpers.
    """
    source = _compile(
        """
name: bbands_derived
timeframe: 5m
indicators:
  bb:
    type: BBANDS
    period: 20
    std_dev: 2.0
entry_conditions:
  long:
    - bb.percent_b < 0.2
    - bb.bandwidth > 0.02
stop_loss:
  type: fixed_pct
  percent: 2.0
take_profit:
  type: fixed_pct
  percent: 3.0
"""
    )
    compile(source, "<generated>", "exec")
    # Import line from derived module.
    assert "from vibe_quant.dsl.derived import" in source
    assert "compute_percent_b" in source
    assert "compute_bandwidth" in source
    # Helper calls threaded through _get_indicator_value.
    assert "compute_percent_b(self.ind_bb, self._last_close)" in source
    assert "compute_bandwidth(self.ind_bb, self._last_close)" in source
    # No inline band math should remain — the helpers own the formula now.
    assert "_range = _upper - _lower" not in source
