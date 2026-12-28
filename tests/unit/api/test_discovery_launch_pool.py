"""Launch-time indicator-pool validation.

A pool the GA genome cannot use must be refused with the pipeline's EXACT
message BEFORE any backtest_runs row or job exists, through the ONE validator
``operators.validate_indicator_pool`` that ``_apply_indicator_pool_filter``
also calls.

"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from httpx import AsyncClient

from tests.unit.api.test_backtest_initial_balance import _run_count
from tests.unit.api.test_liquidation_launch import _PopenPatch
from vibe_quant.db.state_manager import StateManager
from vibe_quant.jobs.manager import BacktestJobManager

pytestmark = pytest.mark.usefixtures("pristine_ga_pool")

if TYPE_CHECKING:
    from httpx import AsyncClient

    from vibe_quant.db.state_manager import StateManager
    from vibe_quant.jobs.manager import BacktestJobManager


_BODY: dict[str, object] = {
    "symbols": ["BTCUSDT"],
    "timeframes": ["4h"],
    "population": 12,
    "generations": 10,
}


def _available_pool_names() -> list[str]:
    from vibe_quant.discovery.genome import MA_POOL
    from vibe_quant.discovery.operators import INDICATOR_POOL, _ensure_pool

    _ensure_pool()
    return sorted(set(INDICATOR_POOL) | set(MA_POOL))


def _unknown_pool_message(unknown: list[str]) -> str:
    """The pipeline's exact unknown-names message, spelled out independently."""
    return (
        "indicator_pool contains names not available for GA discovery: "
        f"{sorted(unknown)}. Available: {_available_pool_names()}. "
        "(Price-vs-MA plugins (KAMA/VIDYA/FRAMA) enable MA genes; other "
        "threshold_range=None indicators cannot form a threshold gene.)"
    )


@pytest.mark.parametrize(
    ("pool", "unknown"),
    [
        (["STOCH", "CCI", "ROC", "ATR"], ["ATR"]),
        (["NOPE"], ["NOPE"]),
    ],
    ids=["one-unknown", "all-unknown"],
)
async def test_launch_pool_the_ga_cannot_use_is_422_before_any_run(
    client: tuple[AsyncClient, StateManager, BacktestJobManager],
    pool: list[str],
    unknown: list[str],
) -> None:
    """P1: unknown names -> 422 with the validator's exact text, no run, no job."""
    ac, state, job_mgr = client
    before = _run_count(state)

    with _PopenPatch(job_mgr) as popen:
        r = await ac.post("/api/discovery/launch", json={**_BODY, "indicator_pool": pool})

    assert r.status_code == 422, r.text
    assert r.json()["detail"] == _unknown_pool_message(unknown)
    assert _run_count(state) == before
    assert popen.call_count == 0


async def test_launch_empty_pool_is_422_before_any_run(
    client: tuple[AsyncClient, StateManager, BacktestJobManager],
) -> None:
    """P3: an empty pool is refused; omitting it (null) selects the default."""
    ac, state, job_mgr = client
    before = _run_count(state)

    with _PopenPatch(job_mgr) as popen:
        r = await ac.post("/api/discovery/launch", json={**_BODY, "indicator_pool": []})

    assert r.status_code == 422, r.text
    assert (
        r.json()["detail"]
        == "indicator_pool must not be empty; omit it (null) to use the default pool"
    )
    assert _run_count(state) == before
    assert popen.call_count == 0


async def test_launch_context_indicator_pool_is_accepted(
    client: tuple[AsyncClient, StateManager, BacktestJobManager],
) -> None:
    """P2: FUNDING is a context indicator in the pool, excluded only from the default."""
    ac, state, job_mgr = client

    with _PopenPatch(job_mgr) as popen:
        r = await ac.post(
            "/api/discovery/launch", json={**_BODY, "indicator_pool": ["FUNDING", "RSI"]}
        )

    assert r.status_code == 201, r.text
    run = state.get_backtest_run(r.json()["run_id"])
    assert run is not None
    assert run["parameters"]["indicator_pool"] == ["FUNDING", "RSI"]
    argv = popen.call_args.args[0]
    assert argv[argv.index("--indicator-pool") + 1] == "FUNDING,RSI"


async def test_launch_ma_indicator_pool_is_accepted(
    client: tuple[AsyncClient, StateManager, BacktestJobManager],
) -> None:
    """An MA name is a valid pool entry (it enables that MA's genes)."""
    ac, state, job_mgr = client

    with _PopenPatch(job_mgr) as popen:
        r = await ac.post(
            "/api/discovery/launch", json={**_BODY, "indicator_pool": ["RSI", "VIDYA"]}
        )

    assert r.status_code == 201, r.text
    run = state.get_backtest_run(r.json()["run_id"])
    assert run is not None
    assert run["parameters"]["indicator_pool"] == ["RSI", "VIDYA"]
    argv = popen.call_args.args[0]
    assert argv[argv.index("--indicator-pool") + 1] == "RSI,VIDYA"


async def test_launch_ma_only_pool_is_422_before_any_run(
    client: tuple[AsyncClient, StateManager, BacktestJobManager],
) -> None:
    """MA names alone cannot build the genome's threshold genes."""
    ac, state, job_mgr = client
    before = _run_count(state)

    with _PopenPatch(job_mgr) as popen:
        r = await ac.post("/api/discovery/launch", json={**_BODY, "indicator_pool": ["VIDYA"]})

    assert r.status_code == 422, r.text
    assert "scalar-threshold" in r.json()["detail"]
    assert _run_count(state) == before
    assert popen.call_count == 0


@pytest.mark.parametrize("body_extra", [{}, {"indicator_pool": None}], ids=["omitted", "null"])
async def test_launch_default_pool_unchanged(
    client: tuple[AsyncClient, StateManager, BacktestJobManager],
    body_extra: dict[str, object],
) -> None:
    """P4: null/omitted -> the default pool, no stored key, no CLI flag."""
    ac, state, job_mgr = client

    with _PopenPatch(job_mgr) as popen:
        r = await ac.post("/api/discovery/launch", json={**_BODY, **body_extra})

    assert r.status_code == 201, r.text
    run = state.get_backtest_run(r.json()["run_id"])
    assert run is not None
    assert "indicator_pool" not in run["parameters"]
    assert "--indicator-pool" not in popen.call_args.args[0]
