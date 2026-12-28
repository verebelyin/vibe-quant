"""BNB-discounted fee schedule plumbed through validation runs.

The schedule is venue-level: ``bnb_discount`` / ``fee_tier`` in the run
parameters build a :class:`FeeSchedule` on the validation venue, the
open-position exit-fee estimate uses its taker rate, and the schedule is
recorded in the run notes. The default is VIP0 + BNB; ``bnb_discount: false``
is the opt-out.
"""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

import pytest

from tests.unit.fake_engine import direct_venue
from vibe_quant.db.state_manager import StateManager
from vibe_quant.fees import FeeSchedule
from vibe_quant.validation.extraction import extract_results
from vibe_quant.validation.runner import ValidationRunner, ValidationRunnerError
from vibe_quant.validation.venue import create_venue_config_for_validation

if TYPE_CHECKING:
    from pathlib import Path

    from nautilus_trader.backtest.engine import BacktestEngine

    from vibe_quant.validation.results import ValidationResult

BNB = FeeSchedule(tier="VIP0", bnb_discount=True)

_DSL_CONFIG: dict[str, object] = {
    "name": "test_strategy",
    "description": "Test strategy for validation",
    "version": 1,
    "timeframe": "5m",
    "additional_timeframes": [],
    "indicators": {"rsi": {"type": "RSI", "period": 14, "source": "close"}},
    "entry_conditions": {"long": ["rsi < 30"], "short": ["rsi > 70"]},
    "exit_conditions": {"long": ["rsi > 50"], "short": ["rsi < 50"]},
    "stop_loss": {"type": "fixed_pct", "percent": 2.0},
    "take_profit": {"type": "fixed_pct", "percent": 4.0},
}


@pytest.fixture(autouse=True)
def _no_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the run() path offline: no data-window clamping or detail probing."""
    monkeypatch.setattr(
        ValidationRunner, "_clamp_run_window", lambda self, run_config, tf: (run_config, None)
    )
    monkeypatch.setattr(
        ValidationRunner, "_resolve_detail_timeframe", lambda self, rc, tf, ov: None
    )


def _runner(temp_db: Path, temp_logs: Path) -> ValidationRunner:
    return ValidationRunner(db_path=temp_db, logs_path=temp_logs)


# ---------------------------------------------------------------------------
# Venue schedule from run parameters
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("has_detail_data", [False, True])
def test_validation_params_bnb_discount_sets_venue_schedule(
    temp_db: Path, temp_logs: Path, has_detail_data: bool
) -> None:
    """The schedule survives both venue paths (skipped latency and detail data)."""
    runner = _runner(temp_db, temp_logs)
    try:
        cfg, _launch = direct_venue(
            runner,
            {"parameters": {"bnb_discount": True}},
            None,
            timeframe="1m",
            has_detail_data=has_detail_data,
        )
        assert cfg.fee_schedule.taker_rate == Decimal("0.00045")
        assert cfg.fee_schedule.maker_rate == Decimal("0.00018")
        assert cfg.fee_schedule == BNB
        assert not cfg.fee_schedule.is_instrument_rate

        # fee_tier is a first-class run parameter too (VIP0 is the only tier).
        tier_cfg, _launch = direct_venue(
            runner,
            {"parameters": {"bnb_discount": False}},
            None,
            timeframe="1m",
            has_detail_data=has_detail_data,
        )
        assert tier_cfg.fee_schedule.is_instrument_rate
        assert tier_cfg.fee_schedule.taker_rate == Decimal("0.0005")

        # No fee keys: the default schedule (VIP0 + BNB).
        default_cfg, _launch = direct_venue(
            runner, {"parameters": {}}, None, timeframe="1m", has_detail_data=has_detail_data
        )
        assert default_cfg.fee_schedule == BNB
        assert default_cfg.fee_schedule.taker_rate == Decimal("0.00045")
    finally:
        runner.close()


@pytest.mark.parametrize(
    ("parameters", "match"),
    [
        ({"fee_tier": "VIP9"}, "VIP9"),
        ({"bnb_discount": "true"}, "bnb_discount"),
        ({"bnb_discount": 1}, "bnb_discount"),
        ({"bnb_discount": "yes"}, "bnb_discount"),
        ({"bnb_discount": None}, "bnb_discount"),
    ],
)
def test_validation_bad_fee_param_fails_run(
    temp_db: Path, temp_logs: Path, parameters: dict[str, object], match: str
) -> None:
    """A bad fee parameter fails the run with a clear message, never defaults."""
    state = StateManager(temp_db)
    strategy_id = state.create_strategy(name="bnb_bad_fee", dsl_config=_DSL_CONFIG)
    run_id = state.create_backtest_run(
        strategy_id=strategy_id,
        run_mode="validation",
        symbols=["BTCUSDT"],
        timeframe="5m",
        start_date="2025-01-01",
        end_date="2025-01-31",
        parameters=parameters,
    )
    state.close()

    runner = _runner(temp_db, temp_logs)
    try:
        with pytest.raises(ValidationRunnerError, match=match):
            runner.run(run_id=run_id)
    finally:
        runner.close()

    check = StateManager(temp_db)
    try:
        row = check.get_backtest_run(run_id)
        assert row is not None
        assert row["status"] == "failed"
        assert match in str(row["error_message"])
    finally:
        check.close()


def test_fee_params_not_forwarded_to_strategy_config(temp_db: Path, temp_logs: Path) -> None:
    runner = _runner(temp_db, temp_logs)
    try:
        params = runner._build_strategy_params(
            {"parameters": {"rsi_period": 14, "bnb_discount": True, "fee_tier": "VIP0"}}
        )
    finally:
        runner.close()
    assert params == {"rsi_period": 14}


# ---------------------------------------------------------------------------
# extract_trades forwards the schedule's taker rate to the open-position mark
# ---------------------------------------------------------------------------


def test_open_mark_uses_run_schedule_taker(open_at_end_engine: BacktestEngine) -> None:
    """The run schedule's taker rate prices the mark, not the instrument rate."""
    from types import SimpleNamespace

    positions = list(open_at_end_engine.cache.positions())
    assert len(positions) == 1 and positions[0].is_open  # the flatten never filled
    entry = float(positions[0].avg_px_open)  # latency: next bar close, 10100
    last_close = 10400.0

    tier_venue = create_venue_config_for_validation(latency_preset=None)
    default_venue = create_venue_config_for_validation(latency_preset=None)
    # engine slippage "on" disables post-fill SPEC slippage: same costs as screening.
    for venue in (tier_venue, default_venue):
        venue.fill_config = SimpleNamespace(impact_coefficient=0.1, prob_slippage=1.0)  # type: ignore[assignment]
    tier_venue.fee_schedule = FeeSchedule(bnb_discount=False)

    def extract(venue: object) -> ValidationResult:
        return extract_results(
            1,
            "x",
            open_at_end_engine.get_result(),
            open_at_end_engine,
            venue,  # type: ignore[arg-type]
            primary_timeframe="1m",
            execution_timeframe="1m",
        )

    tier_result = extract(tier_venue)
    default_result = extract(default_venue)

    # NT charged the entry at the instrument's 0.0005 in both runs (the engine's
    # own fee model); only the run-end mark follows the run's schedule.
    entry_fee = 0.05 * entry * 0.0005
    assert tier_result.total_fees == pytest.approx(entry_fee + 0.05 * last_close * 0.0005)
    assert default_result.total_fees == pytest.approx(entry_fee + 0.05 * last_close * 0.00045)
    assert default_result.total_fees < tier_result.total_fees
