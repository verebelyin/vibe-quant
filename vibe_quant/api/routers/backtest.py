"""Backtest launch & job management router."""

from __future__ import annotations

import asyncio
import logging
import sys
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException

from vibe_quant.api import data_precheck, mark_precheck
from vibe_quant.api.deps import (
    get_catalog_manager,
    get_job_manager,
    get_state_manager,
    get_ws_manager,
)
from vibe_quant.api.schemas.backtest import (
    BacktestLaunchRequest,
    BacktestRunResponse,
    CoverageCheckRequest,
    CoverageCheckResponse,
    JobStatusResponse,
)
from vibe_quant.api.ws.manager import ConnectionManager
from vibe_quant.data.catalog import CatalogManager
from vibe_quant.db.state_manager import StateManager
from vibe_quant.dsl.schema import check_strategy_indicator_params
from vibe_quant.jobs.manager import BacktestJobManager
from vibe_quant.sizing_settings import SIZING_FIELDS, SizingSettings
from vibe_quant.utils import log_dir

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/backtest", tags=["backtest"])

StateMgr = Annotated[StateManager, Depends(get_state_manager)]
JobMgr = Annotated[BacktestJobManager, Depends(get_job_manager)]
WsMgr = Annotated[ConnectionManager, Depends(get_ws_manager)]
CatMgr = Annotated[CatalogManager, Depends(get_catalog_manager)]


def _job_info_to_response(info: object) -> JobStatusResponse:
    from vibe_quant.jobs.manager import JobInfo

    if not isinstance(info, JobInfo):
        raise TypeError(f"Expected JobInfo, got {type(info).__name__}")
    return JobStatusResponse(
        run_id=info.run_id,
        pid=info.pid,
        job_type=info.job_type,
        status=info.status.value,
        heartbeat_at=info.heartbeat_at.isoformat() if info.heartbeat_at else None,
        started_at=info.started_at.isoformat() if info.started_at else None,
        completed_at=info.completed_at.isoformat() if info.completed_at else None,
        is_stale=info.is_stale,
    )


def _run_to_response(row: dict[str, object]) -> BacktestRunResponse:
    import json

    symbols = row["symbols"]
    if isinstance(symbols, str):
        symbols = json.loads(symbols)
    params = row["parameters"]
    if isinstance(params, str):
        params = json.loads(params)
    return BacktestRunResponse(
        id=row["id"],  # type: ignore[arg-type]
        strategy_id=row["strategy_id"],  # type: ignore[arg-type]
        run_mode=row["run_mode"],  # type: ignore[arg-type]
        symbols=symbols,  # type: ignore[arg-type]
        timeframe=row["timeframe"],  # type: ignore[arg-type]
        start_date=row["start_date"],  # type: ignore[arg-type]
        end_date=row["end_date"],  # type: ignore[arg-type]
        parameters=params,  # type: ignore[arg-type]
        status=row["status"],  # type: ignore[arg-type]
        started_at=row.get("started_at"),  # type: ignore[arg-type]
        completed_at=row.get("completed_at"),  # type: ignore[arg-type]
        error_message=row.get("error_message"),  # type: ignore[arg-type]
        created_at=row["created_at"],  # type: ignore[arg-type]
    )


def _ensure_strategy(state: StateManager, strategy_id: int) -> None:
    if state.get_strategy(strategy_id) is None:
        raise HTTPException(status_code=404, detail=f"Strategy {strategy_id} not found")


def _reject_unused_indicator_params(state: StateManager, strategy_id: int) -> None:
    """422 an indicator param its type does not declare, before any run row.

    The launch used to accept a stored strategy the save guard rejects (``EMA``
    with ``std_dev``): the run row was created and the job started, and the run
    only failed later. Same check and same message as the strategy save
    (``strategies.py::_reject_unused_indicator_params``), run right after
    ``_ensure_strategy`` and before the post-only / MARK prechecks
    (vibe-quant-9pj1w).
    """
    strategy = state.get_strategy(strategy_id)
    if strategy is None:  # pragma: no cover - _ensure_strategy raised already
        return
    dsl_config = strategy["dsl_config"]
    if not isinstance(dsl_config, dict):
        return
    try:
        check_strategy_indicator_params(dsl_config)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _stored_parameters(parameters: dict[str, object]) -> dict[str, object]:
    """A run's parameters with the sizing keys it did not move off the default stripped.

    The request model has already validated both settings against the ONE shared rule
    (vibe-quant-2gyk1.2 S5), so re-writing them through ``to_params()`` only keeps a
    non-default value (as a float) and drops an explicit default — an explicit-default
    launch then stores byte-identically to a default launch (S2b).
    """
    stored = {key: value for key, value in parameters.items() if key not in SIZING_FIELDS}
    stored.update(SizingSettings.from_params(parameters).to_params())
    return stored


def _fee_parameters(parameters: dict[str, object], bnb_discount: bool) -> dict[str, object]:
    """Stored parameters with the fee opt-out, never the nested spelling of the default.

    The fee schedule is venue-level, so a run stores only the opt-out: ``bnb_discount:
    false``. The nested ``parameters.bnb_discount`` the runners also read is normalized
    here — the default (true) is dropped, and either spelling's false stores the opt-out
    (the top-level false wins, and a top-level default with a nested false opts out).
    """
    stored = {key: value for key, value in parameters.items() if key != "bnb_discount"}
    if not bnb_discount or parameters.get("bnb_discount") is False:
        stored["bnb_discount"] = False
    return stored


# --- Launch endpoints ---


@router.post("/screening", response_model=BacktestRunResponse, status_code=201)
async def launch_screening(
    body: BacktestLaunchRequest,
    state: StateMgr,
    jobs: JobMgr,
    ws: WsMgr,
) -> BacktestRunResponse:
    _ensure_strategy(state, body.strategy_id)
    _reject_unused_indicator_params(state, body.strategy_id)
    # Post-only maker entries are validation-only (screening fills resting
    # limits against the whole strategy bar, so parity is unproven) — refuse
    # before any run row exists (bd vibe-quant-2gyk1.4).
    entry_order: object = body.entry_order
    if entry_order == "market":
        entry_order = body.parameters.get("entry_order", "market")
    if entry_order != "market":
        raise HTTPException(
            status_code=422,
            detail=(
                f"entry_order={entry_order!r} is validation-only "
                "(screening maker-fill parity unproven, bead vibe-quant-7eek0)"
            ),
        )
    # The run's strategy timeframe needs fill ticks over the window, and its
    # context indicators need aux data; refuse before any run row exists rather
    # than failing the run in a subprocess (vibe-quant-b5xfj). The parameters go
    # along because a launch may carry a dsl_override, which the screening CLI
    # runs INSTEAD of the stored DSL (vibe_quant/screening/__main__.py) — the
    # check must use the DSL the run will actually parse.
    strategy = state.get_strategy(body.strategy_id)
    if strategy is None:  # pragma: no cover - _ensure_strategy raised already
        raise HTTPException(status_code=404, detail=f"Strategy {body.strategy_id} not found")
    dsl_config = strategy["dsl_config"]
    # Every other top-level parameter must name a compiled config field of the DSL the
    # subprocess will run; refuse an unknown one (rsi_perid, purpose, ...) before any run
    # row exists instead of silently running the compiled default (vibe-quant-47984).
    await asyncio.to_thread(
        data_precheck.precheck_screening_params,
        dsl_config if isinstance(dsl_config, dict) else {},
        str(strategy["name"]),
        body.parameters,
    )
    await asyncio.to_thread(
        data_precheck.precheck_screening_data,
        dsl_config if isinstance(dsl_config, dict) else {},
        body.symbols,
        body.start_date,
        body.end_date,
        str(strategy["name"]),
        body.parameters,
    )
    # A mode-on run scans MARK 1m bars; refuse before any run row exists rather
    # than failing the run inside apply_liquidation (vibe-quant-592lt).
    if body.liquidation_mode != "off":
        await asyncio.to_thread(
            mark_precheck.precheck_screening,
            body.liquidation_mode,
            body.symbols,
            body.start_date,
            body.end_date,
        )
    # The fee schedule is venue-level. Store bnb_discount only when it is the
    # opt-out (false): a missing key means the BNB default. A nested
    # parameters.bnb_discount is normalized the same way.
    # Sizing keys are stored only when they moved off the shared default (S2b).
    parameters = _stored_parameters(body.parameters)
    parameters = _fee_parameters(parameters, body.bnb_discount)
    # Run-level liquidation mode, stored only when on so default runs' stored
    # parameters are unchanged (E1/E2). The mode-off run imports no liquidation
    # code and its parameters are byte-identical to today (X1).
    if body.liquidation_mode != "off":
        parameters["liquidation_mode"] = body.liquidation_mode
    run_id = state.create_backtest_run(
        strategy_id=body.strategy_id,
        run_mode="screening",
        symbols=body.symbols,
        timeframe=body.timeframe,
        start_date=body.start_date,
        end_date=body.end_date,
        parameters=parameters,
        latency_preset=body.latency_preset,
    )

    from datetime import UTC
    from datetime import datetime as dt

    _ts = dt.now(UTC).strftime("%Y%m%d_%H%M%S")
    log_file = str(log_dir() / f"screening_{run_id}_{_ts}.log")
    command = [
        sys.executable,
        "-m",
        "vibe_quant",
        "screening",
        "run",
        "--run-id",
        str(run_id),
        "--db",
        str(jobs.db_path),
    ]

    try:
        pid = jobs.start_job(run_id, "screening", command, log_file=log_file)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    state.update_backtest_run_status(run_id, "running", pid=pid)
    logger.info("screening job started run_id=%d pid=%d", run_id, pid)

    await ws.broadcast("jobs", {"type": "job_started", "run_id": run_id, "job_type": "screening"})

    row = state.get_backtest_run(run_id)
    if row is None:  # pragma: no cover
        raise HTTPException(status_code=500, detail="Run disappeared after creation")
    return _run_to_response(row)


@router.post("/validation", response_model=BacktestRunResponse, status_code=201)
async def launch_validation(
    body: BacktestLaunchRequest,
    state: StateMgr,
    jobs: JobMgr,
    ws: WsMgr,
) -> BacktestRunResponse:
    _ensure_strategy(state, body.strategy_id)
    _reject_unused_indicator_params(state, body.strategy_id)
    strategy = state.get_strategy(body.strategy_id)
    if strategy is None:  # pragma: no cover - _ensure_strategy raised already
        raise HTTPException(status_code=404, detail=f"Strategy {body.strategy_id} not found")
    dsl_config = strategy["dsl_config"]
    # Every other top-level parameter must name a compiled config field of the stored DSL
    # (validation reads no dsl_override); refuse an unknown one before any run row exists
    # instead of silently running the compiled default (vibe-quant-47984).
    await asyncio.to_thread(
        data_precheck.precheck_validation_params,
        dsl_config if isinstance(dsl_config, dict) else {},
        str(strategy["name"]),
        body.parameters,
    )
    # A mode-on run scans MARK 1m bars over the window validation will actually
    # run on; refuse before any run row exists rather than failing the run
    # inside apply_liquidation (vibe-quant-592lt).
    if body.liquidation_mode != "off":
        await asyncio.to_thread(
            mark_precheck.precheck_validation,
            body.liquidation_mode,
            body.symbols,
            body.start_date,
            body.end_date,
            dsl_config if isinstance(dsl_config, dict) else {},
            str(strategy["name"]),
            body.parameters,
        )
    # The fee schedule is venue-level. Store bnb_discount only when it is the
    # opt-out (false): a missing key means the BNB default. A nested
    # parameters.bnb_discount is normalized the same way.
    # Sizing keys are stored only when they moved off the shared default (S2b).
    parameters = _stored_parameters(body.parameters)
    parameters = _fee_parameters(parameters, body.bnb_discount)
    # Run-level liquidation mode, stored only when on so default runs' stored
    # parameters are unchanged (E1/E2).
    if body.liquidation_mode != "off":
        parameters["liquidation_mode"] = body.liquidation_mode
    # Post-only maker entries are validation-only and opt-in; store the three
    # maker params only for a post_only run so default runs are unchanged.
    if body.entry_order == "post_only":
        parameters["entry_order"] = "post_only"
        parameters["maker_offset_ticks"] = body.maker_offset_ticks
        parameters["maker_entry_timeout_bars"] = body.maker_entry_timeout_bars
    run_id = state.create_backtest_run(
        strategy_id=body.strategy_id,
        run_mode="validation",
        symbols=body.symbols,
        timeframe=body.timeframe,
        start_date=body.start_date,
        end_date=body.end_date,
        parameters=parameters,
        latency_preset=body.latency_preset,
    )

    from datetime import UTC
    from datetime import datetime as dt

    _ts = dt.now(UTC).strftime("%Y%m%d_%H%M%S")
    log_file = str(log_dir() / f"validation_{run_id}_{_ts}.log")
    command = [
        sys.executable,
        "-m",
        "vibe_quant",
        "validation",
        "run",
        "--run-id",
        str(run_id),
        "--db",
        str(jobs.db_path),
    ]

    try:
        pid = jobs.start_job(run_id, "validation", command, log_file=log_file)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    state.update_backtest_run_status(run_id, "running", pid=pid)
    logger.info("validation job started run_id=%d pid=%d", run_id, pid)

    await ws.broadcast("jobs", {"type": "job_started", "run_id": run_id, "job_type": "validation"})

    row = state.get_backtest_run(run_id)
    if row is None:  # pragma: no cover
        raise HTTPException(status_code=500, detail="Run disappeared after creation")
    return _run_to_response(row)


# --- Job management endpoints ---


@router.get("/jobs", response_model=list[JobStatusResponse])
async def list_jobs(jobs: JobMgr) -> list[JobStatusResponse]:
    active = jobs.list_active_jobs()
    return [_job_info_to_response(j) for j in active]


@router.get("/jobs/{run_id}", response_model=JobStatusResponse)
async def get_job(run_id: int, jobs: JobMgr) -> JobStatusResponse:
    info = jobs.get_job_info(run_id)
    if info is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return _job_info_to_response(info)


@router.delete("/jobs/{run_id}", status_code=204)
async def kill_job(run_id: int, jobs: JobMgr, ws: WsMgr) -> None:
    killed = jobs.kill_job(run_id)
    if not killed:
        raise HTTPException(status_code=404, detail="Job not found or not running")
    logger.info("job killed run_id=%d", run_id)
    await ws.broadcast("jobs", {"type": "job_killed", "run_id": run_id})


@router.post("/jobs/{run_id}/sync", response_model=JobStatusResponse)
async def sync_job(run_id: int, jobs: JobMgr, ws: WsMgr) -> JobStatusResponse:
    status = jobs.sync_job_status(run_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Job not found")

    await ws.broadcast("jobs", {"type": "job_synced", "run_id": run_id, "status": status.value})

    info = jobs.get_job_info(run_id)
    if info is None:  # pragma: no cover
        raise HTTPException(status_code=404, detail="Job disappeared after sync")
    return _job_info_to_response(info)


# --- Utility endpoints ---


@router.post("/validate-coverage", response_model=CoverageCheckResponse)
async def validate_coverage(body: CoverageCheckRequest, catalog: CatMgr) -> CoverageCheckResponse:
    from datetime import UTC, datetime

    try:
        req_start = datetime.fromisoformat(body.start_date).replace(tzinfo=UTC)
        req_end = datetime.fromisoformat(body.end_date).replace(tzinfo=UTC)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid date format; use YYYY-MM-DD") from exc
    coverage: dict[str, object] = {}

    for symbol in body.symbols:
        try:
            bars = catalog.get_bars(symbol, body.timeframe, start=req_start, end=req_end)
        except Exception:
            coverage[symbol] = {
                "has_data": False,
                "start_date": body.start_date,
                "end_date": body.end_date,
                "bars": 0,
                "message": "Symbol or timeframe not available in catalog",
            }
            continue

        if not bars:
            date_range = catalog.get_bar_date_range(symbol, body.timeframe)
            if date_range:
                avail_start, avail_end = date_range
                message = (
                    f"No data in requested range; catalog has "
                    f"{avail_start.date()} to {avail_end.date()}"
                )
            else:
                message = "No data for this symbol/timeframe in catalog"
            coverage[symbol] = {
                "has_data": False,
                "start_date": body.start_date,
                "end_date": body.end_date,
                "bars": 0,
                "message": message,
            }
        else:
            actual_start = datetime.fromtimestamp(bars[0].ts_event / 1e9, tz=UTC)
            actual_end = datetime.fromtimestamp(bars[-1].ts_event / 1e9, tz=UTC)
            coverage[symbol] = {
                "has_data": True,
                "start_date": actual_start.date().isoformat(),
                "end_date": actual_end.date().isoformat(),
                "bars": len(bars),
                "message": f"{len(bars):,} bars available",
            }

    return CoverageCheckResponse(coverage=coverage)


@router.post("/jobs/cleanup-stale")
async def cleanup_stale_jobs(jobs: JobMgr, ws: WsMgr) -> dict[str, int]:
    count = jobs.cleanup_stale_jobs()
    if count > 0:
        logger.info("cleaned up %d stale jobs", count)
        await ws.broadcast("jobs", {"type": "stale_cleanup", "count": count})
    return {"cleaned": count}
