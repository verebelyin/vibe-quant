"""``GET /api/results/runs/{id}`` and ``/sweeps`` carry the run's cost edge (clmmc.11 T3).

Validation runs read ``notes.cost_edge``; screening runs read the best sweep row's four
columns. Missing or unreadable inputs are ``null``, never 0 bps and never NaN (R18, R27).
"""

from __future__ import annotations

from pathlib import Path  # noqa: TCH003
from typing import TYPE_CHECKING, Any

import pytest
from httpx import ASGITransport, AsyncClient

from vibe_quant.api.app import create_app
from vibe_quant.db.state_manager import StateManager

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

KEYS = ("turnover", "gross_edge_bps", "cost_paid_bps", "breakeven_fee_bps")
NONE = dict.fromkeys(KEYS)


@pytest.fixture()
async def api(tmp_path: Path) -> AsyncIterator[tuple[AsyncClient, StateManager]]:
    app = create_app()
    state = StateManager(db_path=tmp_path / "test.db")
    _ = state.conn
    app.state.state_manager = state
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client, state
    state.close()


def _run(state: StateManager, mode: str) -> int:
    return state.create_backtest_run(
        strategy_id=None,
        run_mode=mode,
        symbols=["BTCUSDT"],
        timeframe="4h",
        start_date="2024-01-01",
        end_date="2024-12-31",
        parameters={},
    )


async def _cost_edge(client: AsyncClient, run_id: int) -> Any:
    r = await client.get(f"/api/results/runs/{run_id}")
    assert r.status_code == 200, r.text
    return r.json()["cost_edge"]


async def test_screening_run_reads_the_best_sweep_row(
    api: tuple[AsyncClient, StateManager],
) -> None:
    """R27: the screening summary is the best (Pareto) row's four columns; /sweeps lists
    every row's own values."""
    client, state = api
    run_id = _run(state, "screening")
    state.save_sweep_results_batch(
        run_id,
        [
            {
                "parameters": {"x": 1}, "sharpe_ratio": 0.5, "is_pareto_optimal": False,
                "turnover": 400.0, "gross_edge_bps": -62.5, "cost_paid_bps": 12.5,
                "breakeven_fee_bps": -62.5,
            },
            {
                "parameters": {"x": 2}, "sharpe_ratio": 1.0, "is_pareto_optimal": True,
                "turnover": 1250.0, "gross_edge_bps": 40.0, "cost_paid_bps": 8.0,
                "breakeven_fee_bps": 38.0,
            },
        ],
    )  # fmt: skip

    assert await _cost_edge(client, run_id) == {
        "turnover": 1250.0,
        "gross_edge_bps": 40.0,
        "cost_paid_bps": 8.0,
        "breakeven_fee_bps": 38.0,
    }
    r = await client.get(f"/api/results/runs/{run_id}/sweeps")
    assert r.status_code == 200
    assert [{k: row[k] for k in KEYS} for row in r.json()] == [
        {"turnover": 1250.0, "gross_edge_bps": 40.0, "cost_paid_bps": 8.0,
         "breakeven_fee_bps": 38.0},
        {"turnover": 400.0, "gross_edge_bps": -62.5, "cost_paid_bps": 12.5,
         "breakeven_fee_bps": -62.5},
    ]  # fmt: skip


@pytest.mark.parametrize(
    ("columns", "expected"),
    [
        ({}, None),  # written before the columns existed: NULL -> not recorded
        ({"turnover": 0.0}, {**NONE, "turnover": 0.0}),  # no fills
    ],
    ids=["pre-migration", "no-fills"],
)
async def test_screening_run_without_a_recorded_edge(
    api: tuple[AsyncClient, StateManager], columns: dict[str, float], expected: Any
) -> None:
    client, state = api
    run_id = _run(state, "screening")
    state.save_sweep_results_batch(
        run_id, [{"parameters": {"x": 1}, "sharpe_ratio": 1.0, **columns}]
    )

    assert await _cost_edge(client, run_id) == expected
