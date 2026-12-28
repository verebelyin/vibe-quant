"""``parameters.fee_tier`` / ``parameters.bnb_discount`` on the backtest launch API (R19).

The runner builds the fee schedule from the nested run parameters, so a bad tier used to
launch a run that failed later, and an unhashable tier (a list, a dict) was a 500. Both
routes now take the nested fee keys through the ONE shared rule (``FeeSchedule``): an
invalid value is a 422 naming the failing field, no run row is created and
``subprocess.Popen`` is never called.
"""

from __future__ import annotations

from typing import Any  # noqa: TCH003
from unittest.mock import patch

import pytest
from httpx import AsyncClient  # noqa: TCH002

from tests.unit.api.test_backtest_initial_balance import _body, _run_count
from vibe_quant.db.state_manager import StateManager  # noqa: TCH001
from vibe_quant.fees import BINANCE_USDTM_TIERS
from vibe_quant.jobs.manager import BacktestJobManager  # noqa: TCH001

ENDPOINTS = ("screening", "validation")
KNOWN = sorted(BINANCE_USDTM_TIERS)


@pytest.mark.parametrize("endpoint", ENDPOINTS)
@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        pytest.param(
            {"fee_tier": ["VIP0"]},
            f"parameters.fee_tier: unknown fee tier ['VIP0']; known tiers: {KNOWN}",
            id="list",
        ),
        pytest.param(
            {"fee_tier": "VIP12"},
            f"parameters.fee_tier: unknown fee tier 'VIP12'; known tiers: {KNOWN}",
            id="unknown",
        ),
        pytest.param(
            {"fee_tier": {"a": 1}},
            f"parameters.fee_tier: unknown fee tier {{'a': 1}}; known tiers: {KNOWN}",
            id="dict",
        ),
        pytest.param(
            {"fee_tier": None},
            f"parameters.fee_tier: unknown fee tier None; known tiers: {KNOWN}",
            id="null",
        ),
        pytest.param(
            {"bnb_discount": "yes"},
            "parameters.bnb_discount: bnb_discount must be a bool, got 'yes'",
            id="bnb-not-bool",
        ),
    ],
)
async def test_invalid_fee_parameters_are_422_and_never_launch(
    client: tuple[AsyncClient, StateManager, BacktestJobManager],
    endpoint: str,
    parameters: dict[str, Any],
    message: str,
) -> None:
    """R19: 422 naming the failing field, no run row, Popen never called."""
    ac, state, job_mgr = client
    before = _run_count(state)
    with (
        patch.object(job_mgr, "is_process_alive", return_value=True),
        patch("subprocess.Popen") as mock_popen,
    ):
        mock_popen.return_value.pid = 12345
        response = await ac.post(f"/api/backtest/{endpoint}", json=_body(state, parameters))

    assert response.status_code == 422, response.text
    assert [e["msg"] for e in response.json()["detail"]] == [f"Value error, {message}"]
    assert _run_count(state) == before
    assert mock_popen.call_count == 0


@pytest.mark.parametrize("endpoint", ENDPOINTS)
async def test_valid_fee_parameters_launch_and_are_stored_unchanged(
    client: tuple[AsyncClient, StateManager, BacktestJobManager], endpoint: str
) -> None:
    """The known tier launches; the BNB default is the default and is not stored."""
    ac, state, job_mgr = client
    with (
        patch.object(job_mgr, "is_process_alive", return_value=True),
        patch("subprocess.Popen") as mock_popen,
    ):
        mock_popen.return_value.pid = 12345
        response = await ac.post(
            f"/api/backtest/{endpoint}",
            json=_body(state, {"fee_tier": "VIP0", "bnb_discount": True}),
        )

    assert response.status_code == 201, response.text
    run = state.get_backtest_run(response.json()["id"])
    assert run is not None
    assert run["parameters"]["fee_tier"] == "VIP0"
    # The enabled discount is the launch default: a missing key means BNB on (D3-1).
    assert "bnb_discount" not in run["parameters"]
