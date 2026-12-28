"""Shared launcher for screening/validation backtest subprocess jobs."""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from fastapi import HTTPException

from vibe_quant.utils import log_dir

if TYPE_CHECKING:
    from vibe_quant.db.state_manager import StateManager
    from vibe_quant.jobs.manager import BacktestJobManager


def launch_backtest_job(
    state: StateManager,
    jobs: BacktestJobManager,
    run_id: int,
    job_type: str,
) -> int:
    """Start a screening/validation subprocess for a backtest run."""
    _ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    log_file = str(log_dir() / f"{job_type}_{run_id}_{_ts}.log")
    command = [
        sys.executable,
        "-m",
        "vibe_quant",
        job_type,
        "run",
        "--run-id",
        str(run_id),
        "--db",
        str(jobs.db_path),
    ]
    try:
        pid = jobs.start_job(run_id, job_type, command, log_file=log_file)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    state.update_backtest_run_status(run_id, "running", pid=pid)
    return pid
