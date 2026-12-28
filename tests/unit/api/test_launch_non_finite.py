"""NaN / Infinity / -Infinity in a launch body -> readable 422, never 500, never 201.

The three launch routes (``POST /api/backtest/screening``,
``/api/backtest/validation``, ``/api/discovery/launch``) parse with Starlette's
``request.json()``, i.e. ``json.loads``, which accepts the bare literals ``NaN``,
``Infinity`` and ``-Infinity``. Measured on HEAD:

- ``parameters.rsi_period=NaN`` -> 201 (the run launched with a NaN parameter);
- ``parameters.leverage=NaN`` / top-level ``leverage=nan`` -> 500, because FastAPI
  cannot serialise the ``RequestValidationError`` whose ``input`` is NaN
  (``json.dumps(..., allow_nan=False)``).

Contract: a non-finite float anywhere in the body is a 422 whose detail names the
dotted path and ``must be a finite number``; a body that only has finite numbers
keeps today's outcome.

regression: vibe-quant-z9qzi
"""

from __future__ import annotations

import json
from typing import Any  # noqa: TCH003

import pytest
from httpx import AsyncClient  # noqa: TCH002

from tests.unit.api.test_backtest_sizing_api import _launch
from vibe_quant.db.state_manager import StateManager  # noqa: TCH001
from vibe_quant.jobs.manager import BacktestJobManager  # noqa: TCH001

SUFFIX = "must be a finite number"


def _run_count(state: StateManager) -> int:
    return int(state.conn.execute("SELECT COUNT(*) FROM backtest_runs").fetchone()[0])


def _backtest_body(state: StateManager, parameters: dict[str, Any]) -> dict[str, Any]:
    return {
        "strategy_id": state.create_strategy(name="finite_api", dsl_config={}),
        "symbols": ["BTCUSDT"],
        "timeframe": "1m",
        "start_date": "2025-01-01",
        "end_date": "2025-02-01",
        "parameters": parameters,
    }


_DISCOVERY_BODY: dict[str, Any] = {
    "symbols": ["BTCUSDT"],
    "timeframes": ["4h"],
    "population": 12,
    "generations": 10,
}


# --- backtest screening + validation: non-finite anywhere in parameters ---

_BACKTEST_NON_FINITE = [
    pytest.param({"rsi_period": float("nan")}, "parameters.rsi_period", id="nan-param"),
    pytest.param({"leverage": float("inf")}, "parameters.leverage", id="pos-inf-leverage"),
    pytest.param(
        {"initial_balance": float("-inf")}, "parameters.initial_balance", id="neg-inf-balance"
    ),
    pytest.param(
        {"sma_weights": [1, 2, float("nan")]},
        "parameters.sma_weights.2",
        id="nan-in-list",
    ),
    pytest.param(
        {"nested": [{"x": float("inf")}]},
        "parameters.nested.0.x",
        id="inf-deep-nested",
    ),
]


@pytest.mark.parametrize("endpoint", ["screening", "validation"])
@pytest.mark.parametrize(("parameters", "path"), _BACKTEST_NON_FINITE)
async def test_backtest_non_finite_is_422_named_and_never_launches(
    client: tuple[AsyncClient, StateManager, BacktestJobManager],
    endpoint: str,
    parameters: dict[str, Any],
    path: str,
) -> None:
    ac, state, job_mgr = client
    before = _run_count(state)

    r, popen = await _launch(
        ac, job_mgr, f"/api/backtest/{endpoint}", _backtest_body(state, parameters)
    )

    assert r.status_code == 422, r.text
    assert f"{path}: {SUFFIX}" in r.text
    assert _run_count(state) == before
    assert popen.call_count == 0


# --- discovery launch: non-finite in a top-level field or a nested list ---

_DISCOVERY_NON_FINITE = [
    pytest.param({"leverage": float("nan")}, "leverage", id="nan-leverage"),
    pytest.param({"leverage": float("inf")}, "leverage", id="pos-inf-leverage"),
    pytest.param(
        {"liquidation_leverage": float("-inf")}, "liquidation_leverage", id="neg-inf-alias"
    ),
    pytest.param(
        {"cross_window_months": [1, float("nan")]},
        "cross_window_months.1",
        id="nan-in-list",
    ),
    # A non-finite number plus another before-validator error (null leverage) must still
    # name the non-finite path: the finite diagnostic is never hidden (review B1).
    pytest.param(
        {"leverage": None, "mutation_rate": float("nan")}, "mutation_rate", id="null-lev-nan-rate"
    ),
    pytest.param(
        {"liquidation_leverage": None, "leverage": float("inf")},
        "leverage",
        id="null-alias-inf-lev",
    ),
]


@pytest.mark.parametrize(("override", "path"), _DISCOVERY_NON_FINITE)
async def test_discovery_non_finite_is_422_named_and_never_launches(
    client: tuple[AsyncClient, StateManager, BacktestJobManager],
    override: dict[str, Any],
    path: str,
) -> None:
    ac, state, job_mgr = client
    before = _run_count(state)

    r, popen = await _launch(ac, job_mgr, "/api/discovery/launch", {**_DISCOVERY_BODY, **override})

    assert r.status_code == 422, r.text
    assert f"{path}: {SUFFIX}" in r.text
    assert _run_count(state) == before
    assert popen.call_count == 0


# --- finite / non-numeric bodies keep today's outcome ---


@pytest.mark.parametrize("endpoint", ["screening", "validation"])
async def test_backtest_finite_numbers_still_launch(
    client: tuple[AsyncClient, StateManager, BacktestJobManager], endpoint: str
) -> None:
    ac, state, job_mgr = client

    r, popen = await _launch(
        ac,
        job_mgr,
        f"/api/backtest/{endpoint}",
        _backtest_body(state, {"initial_balance": 1000, "leverage": 20, "rsi_period": 14}),
    )

    assert r.status_code == 201, r.text
    assert popen.call_count == 1


@pytest.mark.parametrize("endpoint", ["screening", "validation"])
async def test_backtest_non_numeric_param_values_unchanged(
    client: tuple[AsyncClient, StateManager, BacktestJobManager], endpoint: str
) -> None:
    """A numeric string / bool / None parameter is not a float and is untouched."""
    ac, state, job_mgr = client

    r, _popen = await _launch(
        ac,
        job_mgr,
        f"/api/backtest/{endpoint}",
        _backtest_body(
            state,
            {"initial_balance": 1000, "rsi_period": "14", "use_filter": True, "note": None},
        ),
    )

    assert r.status_code == 201, r.text


async def test_discovery_finite_numbers_still_launch(
    client: tuple[AsyncClient, StateManager, BacktestJobManager],
) -> None:
    ac, _state, job_mgr = client

    r, popen = await _launch(
        ac, job_mgr, "/api/discovery/launch", {**_DISCOVERY_BODY, "leverage": 20}
    )

    assert r.status_code == 201, r.text
    assert popen.call_count == 1


# --- any other 422 whose error input holds a non-finite float must serialise ---


def test_validation_error_with_non_finite_input_serialises() -> None:
    """The handler makes a non-finite ``input``/``ctx`` JSON-safe (never a 500)."""
    from fastapi.exceptions import RequestValidationError

    from vibe_quant.api.app import _json_safe_validation_errors

    exc = RequestValidationError(
        [
            {
                "type": "greater_than_equal",
                "loc": ("body", "population"),
                "msg": "Input should be greater than or equal to 2",
                "input": float("nan"),
                "ctx": {"ge": 2},
            }
        ]
    )

    payload = _json_safe_validation_errors(exc)

    assert json.loads(json.dumps(payload, allow_nan=False))["detail"][0]["input"] == "nan"
