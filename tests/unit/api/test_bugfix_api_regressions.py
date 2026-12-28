from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from vibe_quant.db.state_manager import StateManager

if TYPE_CHECKING:
    from pathlib import Path

    from httpx import AsyncClient


@pytest.fixture()
def client(integration_client: AsyncClient) -> AsyncClient:
    return integration_client


@pytest.fixture()
def state_mgr(tmp_db: Path) -> StateManager:
    """Bare StateManager for direct DB manipulation in tests."""
    mgr = StateManager(db_path=tmp_db)
    _ = mgr.conn
    return mgr


_STRATEGY_BODY = {
    "name": "regression_test",
    "dsl_config": {"entry": "sma_cross", "exit": "trailing_stop"},
    "description": "regression test strategy",
    "strategy_type": "technical",
}


async def test_strategy_name_update_persisted(client: AsyncClient) -> None:
    """PUT /api/strategies/{id} with new name must persist through GET."""
    cr = await client.post("/api/strategies", json=_STRATEGY_BODY)
    assert cr.status_code == 201
    sid = cr.json()["id"]

    r = await client.put(f"/api/strategies/{sid}", json={"name": "new_name"})
    assert r.status_code == 200
    assert r.json()["name"] == "new_name"

    g = await client.get(f"/api/strategies/{sid}")
    assert g.status_code == 200
    assert g.json()["name"] == "new_name"


async def test_end_date_filter_includes_runs_on_that_date(
    client: AsyncClient, state_mgr: StateManager
) -> None:
    """GET /api/results/runs?end_date=<date> must include runs created on that date."""
    cr = await client.post("/api/strategies", json=_STRATEGY_BODY)
    sid = cr.json()["id"]

    run_id = state_mgr.create_backtest_run(
        strategy_id=sid,
        run_mode="screening",
        symbols=["BTCUSDT"],
        timeframe="1h",
        start_date="2025-01-01",
        end_date="2025-06-01",
        parameters={},
    )
    assert run_id > 0

    run = state_mgr.get_backtest_run(run_id)
    assert run is not None
    created_date = run["created_at"][:10]  # "YYYY-MM-DD"

    r = await client.get(f"/api/results/runs?end_date={created_date}")
    assert r.status_code == 200
    run_ids = [rr["id"] for rr in r.json()["runs"]]
    assert run_id in run_ids


async def test_equity_curve_uses_actual_starting_balance(
    client: AsyncClient, state_mgr: StateManager
) -> None:
    """Equity curve must start from the run's starting_balance, not hardcoded 10k."""
    cr = await client.post("/api/strategies", json=_STRATEGY_BODY)
    sid = cr.json()["id"]

    run_id = state_mgr.create_backtest_run(
        strategy_id=sid,
        run_mode="validation",
        symbols=["ETHUSDT"],
        timeframe="4h",
        start_date="2025-01-01",
        end_date="2025-06-01",
        parameters={},
    )

    state_mgr.save_backtest_result(run_id, {"starting_balance": 50_000.0})

    state_mgr.save_trades_batch(
        run_id,
        [
            {
                "symbol": "ETHUSDT",
                "direction": "long",
                "leverage": 1,
                "entry_time": "2025-02-01T00:00:00",
                "exit_time": "2025-02-02T00:00:00",
                "entry_price": 3000.0,
                "exit_price": 3100.0,
                "quantity": 1.0,
                "net_pnl": 100.0,
            }
        ],
    )

    r = await client.get(f"/api/results/runs/{run_id}/equity-curve")
    assert r.status_code == 200
    points = r.json()
    assert len(points) >= 2
    assert points[0]["equity"] == 50_000.0
    # Second point = starting_balance + net_pnl
    assert points[1]["equity"] == 50_100.0


async def test_validate_coverage_endpoint_smoke(client: AsyncClient) -> None:
    """POST /api/backtest/validate-coverage must not crash (DI wired correctly)."""
    r = await client.post(
        "/api/backtest/validate-coverage",
        json={
            "symbols": ["BTCUSDT"],
            "timeframe": "1h",
            "start_date": "2025-01-01",
            "end_date": "2025-06-01",
        },
    )
    assert r.status_code == 200
    data = r.json()
    assert "coverage" in data
    assert "BTCUSDT" in data["coverage"]


async def test_system_info_table_counts_no_error(client: AsyncClient) -> None:
    """GET /api/settings/system-info must return without error (whitelist-safe)."""
    r = await client.get("/api/settings/system-info")
    assert r.status_code == 200
    data = r.json()
    assert "nt_version" in data
    assert "python_version" in data
    assert "table_counts" in data
    counts = data["table_counts"]
    # All returned tables must be from the known whitelist
    known = {
        "strategies",
        "sizing_configs",
        "risk_configs",
        "backtest_runs",
        "backtest_results",
        "trades",
        "sweep_results",
        "background_jobs",
        "consistency_checks",
    }
    assert counts and set(counts) <= known
