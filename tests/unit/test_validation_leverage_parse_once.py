"""Validation parses the run's liquidation settings exactly once (R5(2)).

``run`` resolves ``liquidation_mode`` + ``leverage`` once during setup
and hands the SAME settings to the venue config and to every extraction (a re-parse per
caller could one day disagree with the validated value). The real ``_run_backtest`` runs here;
only the NT node and the result extraction are replaced.

regression: vibe-quant-6wq6w
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from vibe_quant.data.catalog import CatalogManager
from vibe_quant.db.state_manager import StateManager
from vibe_quant.launch_settings import PARSE_ORDER, Field
from vibe_quant.liquidation_settings import LiquidationSettings
from vibe_quant.validation.results import ValidationResult
from vibe_quant.validation.runner import ValidationRunner, ValidationRunnerError

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path

_COVERED = (datetime(2024, 1, 1, tzinfo=UTC), datetime(2026, 3, 17, tzinfo=UTC))


def date_range(
    self: CatalogManager, symbol: str, interval: str
) -> tuple[datetime, datetime] | None:
    return _COVERED if interval == "1m" else None


class _OkNode:
    """A BacktestNode whose run finishes instantly with an empty result."""

    def __init__(self, configs: list[Any]) -> None:
        pass

    def build(self) -> None:
        pass

    def run(self) -> None:
        pass

    def get_engine(self, _id: object) -> SimpleNamespace:
        result = SimpleNamespace(
            iterations=1, total_events=1, total_orders=0, total_positions=0, elapsed_time=86_400.0
        )
        return SimpleNamespace(get_result=lambda: result)

    def get_engines(self) -> list[Any]:
        return []

    def dispose(self) -> None:
        pass


def _offline_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, node_cls: type[Any]
) -> None:
    """Point validation offline: 1m coverage, tmp catalog, bar preflight, stub extraction."""
    import nautilus_trader.backtest.node as nt_node

    import vibe_quant.data.catalog as catalog_mod
    import vibe_quant.validation.extraction as extraction_mod
    from vibe_quant.screening import nt_runner

    monkeypatch.setattr(CatalogManager, "get_bar_date_range", date_range)
    monkeypatch.setattr(catalog_mod, "DEFAULT_CATALOG_PATH", tmp_path / "catalog")
    monkeypatch.setattr(nt_node, "BacktestNode", node_cls)
    monkeypatch.setattr(nt_runner, "require_bars_in_window", lambda *a, **k: None)
    monkeypatch.setattr(extraction_mod, "maker_entry_stats", lambda *a, **kw: {})


def _stub_extract(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replace ``_extract_results`` with a recording stub that returns 3 trades."""
    calls: list[dict[str, Any]] = []

    def fake_extract(self: ValidationRunner, **kw: Any) -> ValidationResult:
        calls.append(kw)
        return ValidationResult(run_id=kw["run_id"], strategy_name="p", total_trades=3)

    monkeypatch.setattr(ValidationRunner, "_extract_results", fake_extract)
    return calls


@pytest.fixture
def extracted(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[dict[str, Any]]:
    """Offline validation setup; the kwargs of every ``_extract_results`` call are recorded."""
    _offline_validation(monkeypatch, tmp_path, _OkNode)
    return _stub_extract(monkeypatch)


@pytest.fixture
def parses(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, object]]:
    """One entry per ``LiquidationSettings`` validation (every parse path ends in __post_init__)."""
    seen: list[tuple[str, object]] = []
    original = LiquidationSettings.__post_init__

    def counting(self: LiquidationSettings) -> None:
        seen.append((self.mode, float(self.leverage)))  # type: ignore[arg-type]
        original(self)

    monkeypatch.setattr(LiquidationSettings, "__post_init__", counting)
    return seen


@pytest.fixture
def orders(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Field, ...]]:
    """One entry per ``iter_fields`` call, recording the order the runner walked (R40)."""
    import vibe_quant.validation.runner as runner_mod

    seen: list[tuple[Field, ...]] = []
    original = runner_mod.iter_fields

    def recording(
        params: Mapping[str, object],
        order: tuple[Field, ...],
        *,
        parsed: Mapping[Field, object] | None = None,
    ) -> Iterator[tuple[Field, object]]:
        seen.append(order)
        if parsed is None:
            return original(params, order)
        return original(params, order, parsed=parsed)

    monkeypatch.setattr(runner_mod, "iter_fields", recording)
    return seen


def _launch_dsl(name: str = "parse_once_probe") -> dict[str, object]:
    return {
        "name": name,
        "timeframe": "4h",
        "indicators": {"rsi": {"type": "RSI", "period": 14}},
        "entry_conditions": {"long": ["rsi < 30"]},
        "exit_conditions": {"long": ["rsi > 70"]},
        "stop_loss": {"type": "fixed_pct", "percent": 2.0},
        "take_profit": {"type": "fixed_pct", "percent": 3.0},
    }


def _launch(tmp_path: Path, parameters: dict[str, object], name: str = "parse_once_probe") -> int:
    state = StateManager(tmp_path / "s.db")
    try:
        sid = state.create_strategy(name=name, dsl_config=_launch_dsl(name))
        return state.create_backtest_run(
            strategy_id=sid,
            run_mode="validation",
            symbols=["BTCUSDT"],
            timeframe="4h",
            start_date="2025-01-01",
            end_date="2025-02-01",
            parameters=parameters,
        )
    finally:
        state.close()


def _runner(tmp_path: Path) -> ValidationRunner:
    return ValidationRunner(db_path=tmp_path / "s.db", logs_path=tmp_path / "logs")


@pytest.mark.parametrize(
    "parameters",
    [
        {},
        {"leverage": 3},
        {"liquidation_mode": "isolated", "leverage": 20},
        {"liquidation_mode": "cross", "leverage": 20, "entry_order": "post_only"},
    ],
    ids=["default", "off-3x", "isolated-20x", "cross-20x-with-market-twin"],
)
def test_run_parses_the_liquidation_settings_once(
    tmp_path: Path,
    extracted: list[dict[str, Any]],
    parses: list[tuple[str, object]],
    orders: list[tuple[Field, ...]],
    parameters: dict[str, object],
) -> None:
    run_id = _launch(tmp_path, parameters)
    runner = _runner(tmp_path)
    try:
        runner.run(run_id=run_id)
    finally:
        runner.close()
    expected_mode = str(parameters.get("liquidation_mode", "off"))
    expected_leverage = float(str(parameters.get("leverage", 10)))
    assert parses == [(expected_mode, expected_leverage)]
    # The launch fields are walked ONCE per phase, in the table's order.
    assert orders == [
        PARSE_ORDER["validation_pre_detail"],
        PARSE_ORDER["validation_post_detail"],
    ]
    assert extracted, "the backtest never reached the extraction"
    assert {kw["liquidation_mode"] for kw in extracted} == {expected_mode}
    if parameters.get("entry_order") == "post_only":
        assert len(extracted) == 2  # primary + market twin, still one parse


@pytest.mark.parametrize("bad", [10**400, -(10**400)])
def test_huge_integer_leverage_fails_the_run_not_with_an_overflow(
    tmp_path: Path, extracted: list[dict[str, Any]], bad: int
) -> None:
    run_id = _launch(tmp_path, {"leverage": bad})
    runner = _runner(tmp_path)
    try:
        with pytest.raises(ValidationRunnerError, match=r"\[1, 125\]"):
            runner.run(run_id=run_id)
    finally:
        runner.close()
    state = StateManager(tmp_path / "s.db")
    try:
        row = state.get_backtest_run(run_id)
    finally:
        state.close()
    assert row is not None and row["status"] == "failed"
    assert extracted == []
