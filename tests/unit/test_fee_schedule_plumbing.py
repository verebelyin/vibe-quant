"""BNB fee schedule + post-only refusal plumbing for screening and discovery (D3-2).

The fee schedule is venue-level: ``FeeSchedule`` must
survive the pickling of ``NTBacktestFn`` into worker processes, reach every
``NTScreeningRunner`` it builds including the holdout/cross-window factories,
be readable from the screening pipeline's run parameters, and be recorded in
discovery run notes.  ``entry_order != "market"`` (post-only maker entries) is
validation-only and must fail closed everywhere screening/discovery could run
it (screening maker-fill parity is unproven).
"""

from __future__ import annotations

import json
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import pytest

from tests.unit.discovery_harness import (
    champion_chromosome,
    champion_fitness,
    champion_holdout,
)
from tests.unit.test_run_discovery import drive_run_discovery
from tests.unit.test_screening_liquidation_pipeline import _dsl as _minimal_dsl
from vibe_quant.fees import FeeSchedule
from vibe_quant.launch_settings import LaunchSettings
from vibe_quant.liquidation_settings import LiquidationSettings

if TYPE_CHECKING:
    from pathlib import Path

    from nautilus_trader.backtest.engine import BacktestEngine

BNB = FeeSchedule(tier="VIP0", bnb_discount=True)
_POST_ONLY = "post_only"
# Every spelling that is not exactly "market" must be refused (fail closed).
_NON_MARKET = ["post_only", "POST_ONLY", "limit", "", "Market", "None"]


# ---------------------------------------------------------------------------
# Runner / worker plumbing
# ---------------------------------------------------------------------------


def test_screening_runner_default_schedule_is_bnb() -> None:
    """No fee_schedule -> the default VIP0+BNB schedule on ScheduleFeeModel."""
    from vibe_quant.discovery.backtest_fn import NTBacktestFn
    from vibe_quant.screening.nt_runner import NTScreeningRunner
    from vibe_quant.validation.venue import create_backtest_venue_config

    runner = NTScreeningRunner({}, ["BTCUSDT"], "2024-01-01", "2024-02-01")
    venue = runner._venue_config()
    assert venue.fee_schedule == FeeSchedule()
    assert not venue.fee_schedule.is_instrument_rate
    assert venue.fee_schedule.taker_rate == Decimal("0.00045")
    assert venue.fee_schedule.maker_rate == Decimal("0.00018")

    built = create_backtest_venue_config(venue)
    assert built.fee_model.fee_model_path == ("vibe_quant.validation.fee_model:ScheduleFeeModel")

    # The worker factory's default is the same schedule.
    fn = NTBacktestFn(["BTCUSDT"], "4h", "2024-01-01", "2024-02-01")
    assert fn.fee_schedule == FeeSchedule()


def test_discovery_refuses_post_only() -> None:
    from vibe_quant.discovery.run import _make_nt_backtest_fn

    with pytest.raises(ValueError, match="validation-only"):
        _make_nt_backtest_fn(
            ["BTCUSDT"],
            "4h",
            "2024-01-01",
            "2024-02-01",
            fee_schedule=FeeSchedule(),
            entry_order=_POST_ONLY,
            liquidation=LiquidationSettings(),
        )


# ---------------------------------------------------------------------------
# Discovery CLI + notes
# ---------------------------------------------------------------------------


def test_cli_bnb_discount_flag() -> None:
    """--no-bnb-discount opts out; the default is the BNB discount at VIP0."""
    from vibe_quant.discovery.run_spec import build_parser

    parser = build_parser()
    opted_out = parser.parse_args(["--run-id", "1", "--no-bnb-discount"])
    default = parser.parse_args(["--run-id", "1"])

    assert opted_out.bnb_discount is False
    assert opted_out.fee_tier == "VIP0"
    assert default.bnb_discount is True
    assert default.fee_tier == "VIP0"

    assert FeeSchedule(
        tier=opted_out.fee_tier, bnb_discount=opted_out.bnb_discount
    ).taker_rate == Decimal("0.0005")
    assert FeeSchedule(tier=default.fee_tier, bnb_discount=default.bnb_discount) == FeeSchedule()


def test_discovery_notes_record_fee_schedule() -> None:
    """Discovery run notes carry the effective schedule (default or BNB)."""
    from vibe_quant.discovery.pipeline import DiscoveryResult
    from vibe_quant.discovery.record import provenance_notes

    def notes_for(schedule: FeeSchedule) -> dict[str, object]:
        result = DiscoveryResult(
            generations=[],
            top_strategies=[],
            total_candidates_evaluated=0,
            converged=False,
            convergence_generation=None,
        )
        return provenance_notes(
            result,
            use_mock=True,
            eval_windows_count=1,
            eval_windows=None,
            symbol_agg="portfolio",
            split_ratio=0.0,
            direction=None,
            cross_window_months=[],
            cross_window_min_sharpe=0.5,
            wfa_oos_step_days=0,
            wfa_min_consistency=0.75,
            num_seeds=1,
            seed=42,
            bootstrap_min_sharpe=0.0,
            holdout_min_sharpe=0.0,
            symbols=["BTCUSDT"],
            fee_schedule=schedule,
        )

    assert notes_for(BNB)["fee_schedule"] == {
        "fee_tier": "VIP0",
        "bnb_discount": True,
    }
    assert notes_for(FeeSchedule(bnb_discount=False))["fee_schedule"] == {
        "fee_tier": "VIP0",
        "bnb_discount": False,
    }


# ---------------------------------------------------------------------------
# Fail-closed guard: only the literal "market" passes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("entry_order", _NON_MARKET)
def test_every_non_market_entry_is_refused(entry_order: str) -> None:
    """The guard is `!= "market"`, not `== "post_only"`: case/limit/empty all fail."""
    from vibe_quant.discovery.backtest_fn import NTBacktestFn
    from vibe_quant.screening.nt_runner import NTScreeningRunner
    from vibe_quant.screening.pipeline import create_screening_pipeline

    with pytest.raises(ValueError, match="validation-only"):
        NTScreeningRunner(
            {},
            ["BTCUSDT"],
            "2024-01-01",
            "2024-02-01",
            launch=LaunchSettings(entry_order=entry_order),
        )
    with pytest.raises(ValueError, match="validation-only"):
        NTBacktestFn(["BTCUSDT"], "4h", "2024-01-01", "2024-02-01", entry_order=entry_order)
    with pytest.raises(ValueError, match="validation-only"):
        create_screening_pipeline(
            _minimal_dsl(), use_mock=True, parameters={"entry_order": entry_order}
        )


# ---------------------------------------------------------------------------
# Live discovery CLI: BNB reaches EVERY runner the run builds
# ---------------------------------------------------------------------------


def _discovery_run(db_path: Path) -> int:
    from vibe_quant.db.state_manager import StateManager

    state = StateManager(db_path)
    run_id = state.create_backtest_run(
        strategy_id=None,
        run_mode="discovery",
        symbols=["BTCUSDT"],
        timeframe="1h",
        start_date="2025-01-01",
        end_date="2025-04-01",
        parameters={},
    )
    state.close()
    return run_id


def _run_live_discovery_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str
) -> tuple[list[Any], dict[str, Any]]:
    """Run discovery on the NON-mock path with the engine stubbed out.

    Returns every NTBacktestFn constructed (train, holdout, cross-window / WFA
    factory, full-range headline, continuous-train efficiency) and the notes.
    """
    import vibe_quant.discovery.run as discovery_run
    from vibe_quant.db.state_manager import StateManager
    from vibe_quant.discovery.backtest_fn import NTBacktestFn
    from vibe_quant.discovery.pipeline import DiscoveryPipeline, DiscoveryResult

    built: list[Any] = []
    real_init = NTBacktestFn.__init__

    def recording_init(self: Any, *args: Any, **kwargs: Any) -> None:
        real_init(self, *args, **kwargs)
        built.append(self)

    metrics: dict[str, float | int] = {
        "sharpe_ratio": 1.0, "total_return": 0.05, "max_drawdown": 0.05,
        "profit_factor": 1.5, "total_trades": 100,
    }  # fmt: skip
    monkeypatch.setattr(NTBacktestFn, "__init__", recording_init)
    monkeypatch.setattr(NTBacktestFn, "__call__", lambda self, chrom: dict(metrics))
    monkeypatch.setattr(discovery_run, "_check_data_available", lambda syms: True)

    chrom = champion_chromosome()
    fit = champion_fitness()
    holdout = champion_holdout()

    def fake_run(self: DiscoveryPipeline) -> DiscoveryResult:
        # Exercise the cross-window / WFA factory exactly as the gates do.
        assert self._backtest_fn_factory is not None
        self._backtest_fn_factory("2025-01-10", "2025-01-20")
        return DiscoveryResult(
            generations=[], top_strategies=[(chrom, fit)],
            total_candidates_evaluated=10, converged=True, convergence_generation=1,
            holdout_results=[holdout],
            train_dates=("2025-01-01", "2025-03-01"),
            holdout_dates=("2025-03-01", "2025-04-01"),
        )  # fmt: skip

    monkeypatch.setattr(DiscoveryPipeline, "run", fake_run)
    db = tmp_path / "live.db"
    run_id = _discovery_run(db)
    argv = [
        "--run-id", str(run_id), "--population-size", "6",
        "--max-generations", "1", "--elite-count", "1", "--symbols", "BTCUSDT",
        "--timeframe", "1h", "--start-date", "2025-01-01", "--end-date", "2025-04-01",
        "--eval-windows", "2", "--cross-window-months", "1", "--db", str(db), *extra,
    ]  # fmt: skip
    outcome = drive_run_discovery(db, run_id, argv, discovery_run.NTBacktests())
    assert outcome.exit_code == 0

    state = StateManager(db)
    run = state.get_backtest_run(run_id)
    result = state.get_backtest_result(run_id)
    state.close()
    assert run is not None and run["status"] == "completed"
    assert result is not None
    return built, json.loads(result["notes"])


def test_live_cli_bnb_reaches_every_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Train, holdout, cross/WFA factory, headline and efficiency runners all carry BNB."""
    built, notes = _run_live_discovery_cli(tmp_path, monkeypatch)

    # train GA fn, holdout, factory call, full-range headline, train-range efficiency
    spans = {(fn.start_date, fn.end_date) for fn in built}
    assert ("2025-01-10", "2025-01-20") in spans  # cross-window / WFA factory
    assert ("2025-01-01", "2025-04-01") in spans  # full-range headline
    assert ("2025-01-01", "2025-03-01") in spans  # continuous-train efficiency
    assert len(built) >= 5, spans
    assert [fn.fee_schedule for fn in built] == [BNB] * len(built)
    assert {fn.entry_order for fn in built} == {"market"}
    assert notes["fee_schedule"] == {"fee_tier": "VIP0", "bnb_discount": True}


def test_live_cli_no_bnb_discount_reaches_every_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built, notes = _run_live_discovery_cli(tmp_path, monkeypatch, "--no-bnb-discount")

    assert len(built) >= 5
    tier = FeeSchedule(bnb_discount=False)
    assert [fn.fee_schedule for fn in built] == [tier] * len(built)
    assert notes["fee_schedule"] == {"fee_tier": "VIP0", "bnb_discount": False}


# ---------------------------------------------------------------------------
# Open-position mark uses the run's schedule (screening _extract_metrics)
# ---------------------------------------------------------------------------


def test_screening_open_mark_uses_run_schedule_taker(open_at_end_engine: BacktestEngine) -> None:
    """A BNB screening run charges the BNB taker rate on the end-of-run flatten estimate."""
    from vibe_quant.screening.nt_runner import NTScreeningRunner

    positions = list(open_at_end_engine.cache.positions())
    assert len(positions) == 1 and positions[0].is_open  # never flattened
    entry_fee = 0.05 * float(positions[0].avg_px_open) * 0.0005
    last_close = 10400.0

    def total_fees(schedule: FeeSchedule) -> float:
        runner = NTScreeningRunner(
            {},
            ["BTCUSDT"],
            "1970-01-01",
            "1970-01-02",
            launch=LaunchSettings(fee_schedule=schedule),
        )
        runner._all_timeframes = {"1m"}
        runner._resolved_catalog_path = None  # type: ignore[assignment]
        metrics = runner._extract_metrics(
            {}, open_at_end_engine.get_result(), open_at_end_engine, 0.0
        )
        return metrics.total_fees

    assert total_fees(FeeSchedule()) == pytest.approx(entry_fee + 0.05 * last_close * 0.00045)
    assert total_fees(FeeSchedule(bnb_discount=False)) == pytest.approx(
        entry_fee + 0.05 * last_close * 0.0005
    )


# ---------------------------------------------------------------------------
# Terminal outcomes: real (tiny) runs on the catalog reach `completed` at BNB fees
# ---------------------------------------------------------------------------

_RSI_STRATEGY: dict[str, object] = {
    "name": "plumbing_terminal",
    "timeframe": "4h",
    "indicators": {"rsi": {"type": "RSI", "period": 14}},
    "entry_conditions": {"long": ["rsi < 45"]},
    "exit_conditions": {"long": ["rsi > 55"]},
    "stop_loss": {"type": "fixed_pct", "percent": 2.0},
    "take_profit": {"type": "fixed_pct", "percent": 3.0},
}


def _run_screening_cli(
    db: Path, strategy_id: int, parameters: dict[str, object]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Launch one real screening run through the CLI entrypoint; return (run, metrics)."""
    import argparse

    from vibe_quant.db.state_manager import StateManager
    from vibe_quant.screening.__main__ import cmd_run

    state = StateManager(db)
    run_id = state.create_backtest_run(
        strategy_id=strategy_id,
        run_mode="screening",
        symbols=["BTCUSDT"],
        timeframe="4h",
        start_date="2024-01-01",
        end_date="2024-03-01",
        parameters=parameters,
    )
    state.close()
    assert cmd_run(argparse.Namespace(run_id=run_id, db=str(db))) == 0

    state = StateManager(db)
    try:
        run = state.get_backtest_run(run_id)
        row = state.conn.execute(
            "SELECT total_trades, total_fees, total_return FROM sweep_results WHERE run_id = ?",
            (run_id,),
        ).fetchone()
    finally:
        state.close()
    assert run is not None
    assert row is not None
    return run, {"trades": row[0], "fees": row[1], "return": row[2]}


@pytest.mark.slow(reason="two real NT screening runs on the BTCUSDT 4h catalog")
def test_screening_cli_run_completes_and_charges_bnb_fees(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """No fee key -> pipeline -> runner -> a completed run at the 0.9x BNB fees."""
    from vibe_quant.db.state_manager import StateManager

    db = tmp_path / "screening.db"
    state = StateManager(db)
    strategy_id = state.create_strategy(name="plumbing_terminal", dsl_config=_RSI_STRATEGY)
    state.close()

    default_run, default = _run_screening_cli(db, strategy_id, {})
    default_out = capsys.readouterr().out
    opt_out_run, opt_out = _run_screening_cli(db, strategy_id, {"bnb_discount": False})
    opt_out_out = capsys.readouterr().out

    assert default_run["status"] == opt_out_run["status"] == "completed"
    assert default["trades"] == opt_out["trades"] > 0
    assert opt_out["fees"] > 0
    assert default["fees"] == pytest.approx(0.9 * opt_out["fees"], rel=1e-6)
    assert default["return"] > opt_out["return"]
    # The schedule is logged (no fee_schedule key lands in backtest_runs.parameters).
    assert "'bnb_discount': True" in default_out
    assert "'bnb_discount': False" in opt_out_out
    assert "fee_schedule" not in default_run["parameters"]


def test_discovery_cli_tiny_real_run_completes_and_records_bnb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real (NT, no mocks) tiny discovery run completes with BNB in notes and log."""
    from vibe_quant.db.state_manager import StateManager
    from vibe_quant.discovery import __main__ as cli

    db = tmp_path / "discovery.db"
    state = StateManager(db)
    run_id = state.create_backtest_run(
        strategy_id=None,
        run_mode="discovery",
        symbols=["BTCUSDT"],
        timeframe="4h",
        start_date="2024-01-01",
        end_date="2024-03-01",
        parameters={},
    )
    state.close()
    monkeypatch.setattr(
        "sys.argv",
        [
            "prog", "--run-id", str(run_id), "--population-size", "4",
            "--max-generations", "1", "--elite-count", "1", "--symbols", "BTCUSDT",
            "--timeframe", "4h", "--start-date", "2024-01-01", "--end-date", "2024-03-01",
            "--eval-windows", "1", "--train-test-split", "0", "--max-workers", "-1",
            "--no-dsr", "--no-bootstrap-ci", "--no-buy-hold-gate", "--seed", "7",
            "--db", str(db),
        ],
    )  # fmt: skip
    assert cli.main() == 0

    state = StateManager(db)
    run = state.get_backtest_run(run_id)
    result = state.get_backtest_result(run_id)
    state.close()
    assert run is not None and run["status"] == "completed"
    assert result is not None
    assert json.loads(result["notes"])["fee_schedule"] == {
        "fee_tier": "VIP0",
        "bnb_discount": True,
    }


# ---------------------------------------------------------------------------
# Unhashable tier -> ValueError (R19b); the API tier literal mirrors the table
# ---------------------------------------------------------------------------


def test_fee_tier_literal_matches_the_tier_table() -> None:
    """The discovery API's ``fee_tier`` literal offers exactly the shipped tiers."""
    from typing import get_args

    from vibe_quant.fees import BINANCE_USDTM_TIERS, FeeTier

    assert set(get_args(FeeTier)) == set(BINANCE_USDTM_TIERS)
