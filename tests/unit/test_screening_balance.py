"""Screening honours ``parameters.initial_balance``.

Binding contract rows: R7 (an invalid stored value fails the run through the
``__main__`` except with the ``BalanceConfigError`` text), R8 (the venue,
``_extract_metrics`` and ``last_starting_balance`` all use the parsed balance),
R9 (no kwarg -> 1000) and R12 (every sweep row, the ``-999`` sentinel included,
carries ``starting_balance = float(parsed)``).

R8 is asserted along the whole path, not only at the parser: the venue and
``_extract_metrics`` (below), the runner and the pipeline ``create_screening_pipeline``
builds, and the rows ``save_results`` writes.

R16/R16b (the cross wallet and the tier-cap failure) live in
``tests/unit/test_screening_liquidation.py``, next to the liquidation fixtures.

regression: vibe-quant-zpbmo
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from tests.unit.fake_engine import fake_engine
from vibe_quant.engine_run import SCREENING_ENGINE, EngineSpec
from vibe_quant.launch_settings import LaunchSettings
from vibe_quant.modeled_costs import CostLedger
from vibe_quant.screening.nt_runner import NTScreeningRunner
from vibe_quant.screening.types import BacktestMetrics
from vibe_quant.validation.venue import (
    create_backtest_venue_config,
    create_venue_config_for_screening,
)

if TYPE_CHECKING:
    from pathlib import Path

# No funding archive: these trades are minutes long and cross no settlement, so
# funding is 0 and total_return is exactly NT's pnl% (same seam as
# tests/unit/test_audit_metrics_pf.py).
_NO_ARCHIVE = "/nonexistent/vq_test_funding_archive.db"


def _bt_result(pnl_pct: float, n_positions: int = 0) -> SimpleNamespace:
    """NT BacktestResult stub: ``PnL% (total)`` only, no PnL stats otherwise."""
    return SimpleNamespace(
        total_positions=n_positions,
        elapsed_time=0.0,
        stats_pnls={"USDT": {"PnL% (total)": pnl_pct, "Win Rate": 0.5}},
        stats_returns={},
    )


def _runner(**kwargs: Any) -> NTScreeningRunner:
    return NTScreeningRunner(
        dsl_dict={},
        symbols=["BTCUSDT"],
        start_date="",
        end_date="",
        funding_archive_path=_NO_ARCHIVE,
        **kwargs,
    )


def test_screening_venue_and_metrics_use_initial_balance() -> None:
    """``initial_balance`` 10000 -> venue "10000 USDT" and metrics scaled by 10000.

    Probe: NT pnl% 5.0 with zero funding gives total_return 0.05.
    """
    runner = _runner(launch=LaunchSettings(starting_balance=10000))
    assert create_backtest_venue_config(runner._venue_config()).starting_balances == ["10000 USDT"]

    metrics = runner._extract_metrics(
        {}, _bt_result(5.0), fake_engine([]), time.time(), starting_balance=10000.0
    )
    assert runner.last_starting_balance == 10000.0
    assert metrics.total_return == 0.05


def _guarded_engine() -> SimpleNamespace:
    """Engine stand-in that survives ``_run_backtest``'s log-guard/reset cleanup."""
    analyzer = SimpleNamespace(register_statistic=lambda _stat: None)
    kernel = SimpleNamespace(
        get_log_guard=lambda: None,
        cache=SimpleNamespace(),
        portfolio=SimpleNamespace(analyzer=analyzer),
    )
    return SimpleNamespace(kernel=kernel, trader=SimpleNamespace(strategies=list))


def _engine_spec(tmp_path: Path) -> EngineSpec:
    """A real spec for a stubbed build (``run_engine`` builds a real run config)."""
    return EngineSpec(
        strategy_configs=(),
        data_configs=(),
        venue=create_venue_config_for_screening(starting_balance_usdt=1000),
        start="2024-01-01",
        end="2024-01-02",
        policy=SCREENING_ENGINE,
        cleanup_dirs=(tmp_path,),
    )


def test_run_backtest_hands_extract_metrics_the_runners_balance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``_run_backtest`` divides by the venue's balance, never by a literal.

    The runner is built at 10000, so the value ``_run_backtest`` passes to
    ``_extract_metrics`` — the divisor of every return — must be 10000.0. A
    hard-coded 1000.0 would leave the venue at ``"10000 USDT"`` (R8) while every
    metric was computed against 1000.
    """
    import nautilus_trader.backtest.node as nt_node

    seen: list[float] = []

    class _FakeNode:
        """``BacktestNode`` stand-in: no engine is built and no data is read."""

        def __init__(self, configs: list[Any]) -> None:
            self._config = configs[0]
            self._engine = _guarded_engine()
            self._engine.get_result = lambda: SimpleNamespace(total_orders=0, total_events=0)

        def build(self) -> None:
            return None

        def run(self) -> None:
            return None

        def get_engines(self) -> list[Any]:
            return [self._engine]

        def get_engine(self, _config_id: Any) -> Any:
            return self._engine

        def dispose(self) -> None:
            return None

    def _capture(
        _self: NTScreeningRunner,
        params: dict[str, float | int],
        _bt_result: Any,
        _engine: Any,
        _start_time: float,
        **kwargs: Any,
    ) -> BacktestMetrics:
        seen.append(kwargs["starting_balance"])
        assert isinstance(kwargs["cost_ledger"], CostLedger)  # the run's ledger reaches extraction
        return BacktestMetrics(parameters=params, sharpe_ratio=1.0, total_return=0.1)

    monkeypatch.setattr(nt_node, "BacktestNode", _FakeNode)
    monkeypatch.setattr(
        NTScreeningRunner,
        "_build_engine_spec",
        lambda _self, _params: (_engine_spec(tmp_path), []),
    )
    monkeypatch.setattr(NTScreeningRunner, "_extract_metrics", _capture)

    runner = _runner(launch=LaunchSettings(starting_balance=10000), catalog_path=str(tmp_path))
    # The stubbed config builder skips _ensure_compiled, which is what normally
    # resolves catalog_path into _resolved_catalog_path.
    runner._resolved_catalog_path = tmp_path
    runner._run_backtest({}, time.time())
    assert seen == [10000.0]


def test_screening_engine_none_returns_neg_inf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No engine -> the -inf metrics of an unavailable run, after a real teardown."""
    import nautilus_trader.backtest.node as nt_node

    calls: list[str] = []
    engine = SimpleNamespace(
        kernel=SimpleNamespace(
            get_log_guard=lambda: None,
            cache=SimpleNamespace(),
            portfolio=SimpleNamespace(analyzer=SimpleNamespace(register_statistic=lambda _s: None)),
        ),
        trader=SimpleNamespace(strategies=list),
        reset=lambda: calls.append("reset"),
    )

    class _FakeNode:
        def __init__(self, configs: list[Any]) -> None:
            pass

        def build(self) -> None:
            return None

        def run(self) -> None:
            calls.append("run")

        def get_engines(self) -> list[Any]:
            return [engine]

        def get_engine(self, _config_id: Any) -> Any:
            return None

        def dispose(self) -> None:
            calls.append("dispose")

    def _no_extract(*_a: Any, **_k: Any) -> None:
        raise AssertionError("_extract_metrics called without an engine")

    monkeypatch.setattr(nt_node, "BacktestNode", _FakeNode)
    monkeypatch.setattr(
        NTScreeningRunner,
        "_build_engine_spec",
        lambda _self, _params: (_engine_spec(tmp_path), []),
    )
    monkeypatch.setattr(NTScreeningRunner, "_extract_metrics", _no_extract)

    runner = _runner()
    # The spec stub skips _ensure_compiled, which normally resolves the catalog path.
    runner._resolved_catalog_path = tmp_path
    metrics = runner._run_backtest({}, time.time())

    assert metrics.sharpe_ratio == float("-inf")
    assert metrics.parameters == {}
    assert calls == ["run", "reset", "dispose"]


def _pipeline_with_mixed_runner(starting_balance: int | None) -> Any:
    """A one-worker pipeline whose sweep has one winner and one failed (sentinel) combo."""
    from vibe_quant.screening.pipeline import ScreeningPipeline

    dsl = _dsl()

    class _MixedRunner:
        def __call__(self, params: dict[str, float | int]) -> BacktestMetrics:
            if params.get("rsi.period") == 7:
                raise ValueError("boom")
            return BacktestMetrics(parameters=params, sharpe_ratio=1.0, total_return=0.1)

    kwargs: dict[str, Any] = {"max_workers": 1}
    if starting_balance is not None:
        kwargs["starting_balance"] = starting_balance
    return ScreeningPipeline(dsl=dsl, backtest_runner=_MixedRunner(), **kwargs)


def _dsl() -> Any:
    from vibe_quant.dsl import parse_strategy_string

    return parse_strategy_string(
        """
name: balance_probe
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
sweep:
  rsi.period: [7, 14]
"""
    )


def _saved_rows(tmp_path: Path, starting_balance: int | None) -> list[dict[str, Any]]:
    from vibe_quant.db.state_manager import StateManager
    from vibe_quant.screening.pipeline import FAILED_BACKTEST_SHARPE

    db = tmp_path / "sweep.db"
    state = StateManager(db)
    try:
        state.create_strategy("balance_probe", {"timeframe": "5m", "indicators": {}})
        run_id = state.create_backtest_run(
            strategy_id=None,
            run_mode="screening",
            symbols=["BTCUSDT"],
            timeframe="5m",
            start_date="2024-01-01",
            end_date="2024-02-01",
            parameters={},
        )
        pipeline = _pipeline_with_mixed_runner(starting_balance)
        pipeline.save_results(pipeline.run(), state, run_id)
        rows = state.get_sweep_results(run_id)
    finally:
        state.close()
    assert any(r["sharpe_ratio"] == FAILED_BACKTEST_SHARPE for r in rows), rows
    return rows


def test_sweep_rows_default_to_1000_without_the_kwarg(tmp_path: Path) -> None:
    """Without the kwarg every row (sentinel included) carries 1000.0."""
    rows = _saved_rows(tmp_path, None)
    assert {row["starting_balance"] for row in rows} == {1000.0}


def test_create_screening_pipeline_threads_the_parsed_balance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The factory hands the parsed balance to BOTH constructors.

    A launch that stored ``parameters={"initial_balance": 10000}`` (the UI form
    sends 10000) must build the runner with ``starting_balance=10000`` and return
    a pipeline at 10000, so the run screens — and records — 10000. Dropping
    either forwarding leaves the run silently at the 1000 default.
    """
    from vibe_quant.db.state_manager import StateManager
    from vibe_quant.screening import pipeline as pipeline_mod
    from vibe_quant.screening.pipeline import (
        FAILED_BACKTEST_SHARPE,
        create_screening_pipeline,
    )

    monkeypatch.setattr(pipeline_mod, "resolve_parent_fill_ticks", lambda *a, **k: None)

    built: list[dict[str, Any]] = []

    class _CapturingRunner:
        """``NTScreeningRunner`` stand-in: records its kwargs, fails one combo."""

        def __init__(self, **kwargs: Any) -> None:
            built.append(kwargs)

        def __call__(self, params: dict[str, float | int]) -> BacktestMetrics:
            if params.get("rsi.period") == 7:
                raise ValueError("boom")
            return BacktestMetrics(parameters=params, sharpe_ratio=1.0, total_return=0.1)

    monkeypatch.setattr("vibe_quant.screening.nt_runner.NTScreeningRunner", _CapturingRunner)

    pipeline = create_screening_pipeline(
        _dsl(), symbols=["BTCUSDT"], parameters={"initial_balance": 10000}, max_workers=1
    )
    assert [kwargs["launch"].starting_balance for kwargs in built] == [10000]
    assert pipeline.starting_balance == 10000

    db = tmp_path / "factory.db"
    state = StateManager(db)
    try:
        state.create_strategy("balance_probe", {"timeframe": "5m", "indicators": {}})
        run_id = state.create_backtest_run(
            strategy_id=None,
            run_mode="screening",
            symbols=["BTCUSDT"],
            timeframe="5m",
            start_date="2024-01-01",
            end_date="2024-02-01",
            parameters={"initial_balance": 10000},
        )
        pipeline.save_results(pipeline.run(), state, run_id)
        rows = state.get_sweep_results(run_id)
    finally:
        state.close()
    assert any(row["sharpe_ratio"] == FAILED_BACKTEST_SHARPE for row in rows), rows
    assert {row["starting_balance"] for row in rows} == {10000.0}


@pytest.mark.parametrize("stored", [1000.5, 0, "10000", None])
def test_invalid_stored_balance_fails_the_run(
    tmp_path: Path, stored: object, capsys: pytest.CaptureFixture[str]
) -> None:
    """An invalid stored value fails the run through ``__main__`` with the parser's text."""
    import argparse

    from vibe_quant.db.state_manager import StateManager
    from vibe_quant.screening.__main__ import cmd_run

    db = tmp_path / "invalid.db"
    state = StateManager(db)
    try:
        state.create_strategy("balance_probe", {"timeframe": "5m", "indicators": {}})
        run_id = state.create_backtest_run(
            strategy_id=None,
            run_mode="screening",
            symbols=["BTCUSDT"],
            timeframe="5m",
            start_date="2024-01-01",
            end_date="2024-02-01",
            parameters={"dsl_override": _dsl().model_dump(), "initial_balance": stored},
        )
        state.update_backtest_run_status(run_id, "running")
    finally:
        state.close()

    assert cmd_run(argparse.Namespace(run_id=run_id, db=str(db))) == 1

    state = StateManager(db)
    try:
        run = state.get_backtest_run(run_id)
    finally:
        state.close()
    assert run is not None
    assert run["status"] == "failed"
    assert run["error_message"].startswith(
        "BalanceConfigError: initial_balance must be a whole number"
    )
    # __main__ logs the failure itself (the except at the end of cmd_run).
    assert "initial_balance must be a whole number" in capsys.readouterr().out
