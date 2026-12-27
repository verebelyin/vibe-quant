"""Tests for BacktestJobManager."""

from __future__ import annotations

import signal
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

from vibe_quant.db import StateManager
from vibe_quant.jobs import (
    BacktestJobManager,
    JobInfo,
    JobStatus,
)


class TestJobInfo:
    """Tests for JobInfo dataclass."""

    def test_is_stale_when_running_no_heartbeat(self) -> None:
        """Running job with no heartbeat and old start is stale."""
        old_time = datetime.now(UTC) - timedelta(seconds=200)
        info = JobInfo(
            run_id=1,
            pid=123,
            job_type="screening",
            status=JobStatus.RUNNING,
            heartbeat_at=None,
            started_at=old_time,
            completed_at=None,
            log_file=None,
        )
        assert info.is_stale is True

    def test_is_not_stale_when_recent_heartbeat(self) -> None:
        """Running job with recent heartbeat is not stale."""
        recent = datetime.now(UTC) - timedelta(seconds=10)
        info = JobInfo(
            run_id=1,
            pid=123,
            job_type="screening",
            status=JobStatus.RUNNING,
            heartbeat_at=recent,
            started_at=None,
            completed_at=None,
            log_file=None,
        )
        assert info.is_stale is False

    def test_is_not_stale_when_completed(self) -> None:
        """Completed job is never stale regardless of heartbeat."""
        old_time = datetime.now(UTC) - timedelta(seconds=500)
        info = JobInfo(
            run_id=1,
            pid=123,
            job_type="screening",
            status=JobStatus.COMPLETED,
            heartbeat_at=old_time,
            started_at=old_time,
            completed_at=old_time,
            log_file=None,
        )
        assert info.is_stale is False


class TestBacktestJobManager:
    """Tests for BacktestJobManager."""

    @pytest.fixture
    def manager(self, tmp_path: Path) -> Generator[BacktestJobManager]:
        """Create BacktestJobManager with temp database."""
        db_path = tmp_path / "jobs.db"
        mgr = BacktestJobManager(db_path)
        yield mgr
        mgr.close()

    @pytest.fixture
    def state_manager(self, tmp_path: Path) -> Generator[StateManager]:
        """Create StateManager with same temp database."""
        # Use same db_path as manager
        db_path = tmp_path / "jobs.db"
        mgr = StateManager(db_path)
        yield mgr
        mgr.close()

    @pytest.fixture
    def run_id(self, state_manager: StateManager) -> int:
        """Create a backtest run for testing."""
        strategy_id = state_manager.create_strategy(name="test_strat", dsl_config={})
        return state_manager.create_backtest_run(
            strategy_id=strategy_id,
            run_mode="screening",
            symbols=["BTCUSDT-PERP"],
            timeframe="5m",
            start_date="2024-01-01",
            end_date="2024-12-31",
            parameters={},
        )

    def test_start_job_spawns_process(
        self,
        manager: BacktestJobManager,
        state_manager: StateManager,
        run_id: int,
        tmp_path: Path,
    ) -> None:
        """start_job spawns subprocess and records in db."""
        log_file = str(tmp_path / "test.log")

        # Use a command that exits quickly
        pid = manager.start_job(
            run_id=run_id,
            job_type="screening",
            command=[sys.executable, "-c", "import time; time.sleep(0.1)"],
            log_file=log_file,
        )

        assert pid > 0
        assert manager.get_status(run_id) == JobStatus.RUNNING

        job_info = manager.get_job_info(run_id)
        assert job_info is not None
        assert job_info.pid == pid
        assert job_info.job_type == "screening"
        assert job_info.log_file == log_file

        # Wait for process to finish
        time.sleep(0.2)

    def test_start_job_updates_backtest_runs(
        self,
        manager: BacktestJobManager,
        state_manager: StateManager,
        run_id: int,
    ) -> None:
        """start_job updates backtest_runs table."""
        pid = manager.start_job(
            run_id=run_id,
            job_type="screening",
            command=[sys.executable, "-c", "pass"],
        )

        run = state_manager.get_backtest_run(run_id)
        assert run is not None
        assert run["status"] == "running"
        assert run["pid"] == pid
        assert run["started_at"] is not None

    def test_start_job_prevents_duplicate(
        self,
        manager: BacktestJobManager,
        state_manager: StateManager,
        run_id: int,
    ) -> None:
        """start_job raises error if job already running."""
        manager.start_job(
            run_id=run_id,
            job_type="screening",
            command=[sys.executable, "-c", "import time; time.sleep(10)"],
        )

        with pytest.raises(ValueError, match="already has an active job"):
            manager.start_job(
                run_id=run_id,
                job_type="screening",
                command=[sys.executable, "-c", "pass"],
            )

        # Cleanup
        manager.kill_job(run_id)

    def test_kill_job_terminates_process(
        self,
        manager: BacktestJobManager,
        state_manager: StateManager,
        run_id: int,
    ) -> None:
        """kill_job terminates running process."""
        manager.start_job(
            run_id=run_id,
            job_type="screening",
            command=[sys.executable, "-c", "import time; time.sleep(60)"],
        )

        job_info = manager.get_job_info(run_id)
        assert job_info is not None
        pid = job_info.pid

        result = manager.kill_job(run_id)
        assert result is True
        assert manager.get_status(run_id) == JobStatus.KILLED

        # Verify process is dead (wait up to 1s for termination)
        for _ in range(10):
            if not manager.is_process_alive(pid):
                break
            time.sleep(0.1)
        assert not manager.is_process_alive(pid)

    def test_kill_job_returns_false_if_not_running(
        self,
        manager: BacktestJobManager,
        state_manager: StateManager,
        run_id: int,
    ) -> None:
        """kill_job returns False if job not running."""
        # No job registered
        assert manager.kill_job(run_id) is False

    def test_signal_job_refuses_a_job_that_is_not_running(
        self,
        manager: BacktestJobManager,
        run_id: int,
    ) -> None:
        """A live, verifiably-owned process is still refused unless status is 'running'.

        The process identity matches the row, so only the status guard can refuse: if it
        is dropped, the SIGTERM lands and the process dies.
        """
        from vibe_quant.jobs.manager import process_start_time

        proc = subprocess.Popen(["sleep", "30"])
        try:
            identity = process_start_time(proc.pid)
            assert identity is not None

            def _register(status: str) -> None:
                manager.conn.execute(
                    """INSERT OR REPLACE INTO background_jobs
                       (run_id, pid, pid_start_time, job_type, status, started_at, heartbeat_at)
                       VALUES (?, ?, ?, 'backtest', ?, datetime('now'), datetime('now'))""",
                    (run_id, proc.pid, identity, status),
                )
                manager.conn.commit()

            _register("completed")
            assert manager.signal_job(run_id, signal.SIGTERM) is False
            assert proc.poll() is None, "a completed job's process was signalled"

            _register("running")
            assert manager.signal_job(run_id, signal.SIGTERM) is True
            assert proc.wait(timeout=5) == -signal.SIGTERM
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()

    def test_mark_completed_success(
        self,
        manager: BacktestJobManager,
        state_manager: StateManager,
        run_id: int,
    ) -> None:
        """mark_completed sets status to completed."""
        manager.start_job(
            run_id=run_id,
            job_type="screening",
            command=[sys.executable, "-c", "pass"],
        )

        time.sleep(0.1)  # Let process finish
        manager.mark_completed(run_id)

        assert manager.get_status(run_id) == JobStatus.COMPLETED
        run = state_manager.get_backtest_run(run_id)
        assert run is not None
        assert run["status"] == "completed"
        assert run["completed_at"] is not None

    def test_mark_completed_with_error(
        self,
        manager: BacktestJobManager,
        state_manager: StateManager,
        run_id: int,
    ) -> None:
        """mark_completed with error sets status to failed."""
        manager.start_job(
            run_id=run_id,
            job_type="screening",
            command=[sys.executable, "-c", "pass"],
        )

        time.sleep(0.1)
        manager.mark_completed(run_id, error="Something went wrong")

        assert manager.get_status(run_id) == JobStatus.FAILED
        run = state_manager.get_backtest_run(run_id)
        assert run is not None
        assert run["status"] == "failed"
        assert run["error_message"] == "Something went wrong"

    def test_sync_job_status_detects_dead_process(
        self,
        manager: BacktestJobManager,
        state_manager: StateManager,
        run_id: int,
    ) -> None:
        """sync_job_status detects dead process."""
        manager.start_job(
            run_id=run_id,
            job_type="screening",
            command=[sys.executable, "-c", "pass"],  # Exits immediately
        )

        # Wait for process to exit (up to 1s)
        job_info = manager.get_job_info(run_id)
        assert job_info is not None
        for _ in range(10):
            if not manager.is_process_alive(job_info.pid):
                break
            time.sleep(0.1)

        status = manager.sync_job_status(run_id)
        assert status == JobStatus.FAILED

        run = state_manager.get_backtest_run(run_id)
        assert run is not None
        assert run["status"] == "failed"
        assert "terminated unexpectedly" in run["error_message"]


class TestStaleJobDetection:
    """Tests for stale job detection and cleanup."""

    @pytest.fixture
    def manager(self, tmp_path: Path) -> Generator[BacktestJobManager]:
        """Create BacktestJobManager with temp database."""
        db_path = tmp_path / "stale.db"
        mgr = BacktestJobManager(db_path)
        yield mgr
        mgr.close()

    @pytest.fixture
    def state_manager(self, tmp_path: Path) -> Generator[StateManager]:
        """Create StateManager with same temp database."""
        db_path = tmp_path / "stale.db"
        mgr = StateManager(db_path)
        yield mgr
        mgr.close()

    def test_cleanup_stale_jobs(
        self,
        manager: BacktestJobManager,
        state_manager: StateManager,
    ) -> None:
        """cleanup_stale_jobs kills and marks stale jobs."""
        strategy_id = state_manager.create_strategy(name="cleanup_test", dsl_config={})
        run_id = state_manager.create_backtest_run(
            strategy_id=strategy_id,
            run_mode="screening",
            symbols=["BTCUSDT-PERP"],
            timeframe="5m",
            start_date="2024-01-01",
            end_date="2024-12-31",
            parameters={},
        )

        pid = manager.start_job(
            run_id=run_id,
            job_type="screening",
            command=[sys.executable, "-c", "import time; time.sleep(60)"],
        )

        # Manually set old heartbeat
        old_time = datetime.now(UTC) - timedelta(seconds=200)
        manager.conn.execute(
            "UPDATE background_jobs SET heartbeat_at = ? WHERE run_id = ?",
            (old_time.strftime("%Y-%m-%d %H:%M:%S"), run_id),
        )
        manager.conn.commit()

        count = manager.cleanup_stale_jobs()
        assert count == 1

        assert manager.get_status(run_id) == JobStatus.FAILED
        # Wait up to 1s for process to die
        for _ in range(10):
            if not manager.is_process_alive(pid):
                break
            time.sleep(0.1)
        assert not manager.is_process_alive(pid)


def test_job_manager_conn_fails_closed_on_a_held_lock_and_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A locked migration closes the new connection, caches nothing, and the next
    ``conn`` access (lock released) migrates the legacy DB."""
    import sqlite3

    from vibe_quant.db.connection import get_connection
    from vibe_quant.db.schema import SCHEMA_SQL

    db = tmp_path / "old.db"
    setup = get_connection(db)
    setup.executescript(SCHEMA_SQL)
    setup.execute("ALTER TABLE sweep_results DROP COLUMN mtm_days")
    setup.commit()
    setup.close()

    opened: list[sqlite3.Connection] = []

    def tracking(db_path: Path | None = None) -> sqlite3.Connection:
        conn = get_connection(db_path)
        conn.execute("PRAGMA busy_timeout=50")
        opened.append(conn)
        return conn

    monkeypatch.setattr("vibe_quant.jobs.manager.get_connection", tracking)
    holder = sqlite3.connect(str(db))
    holder.execute("PRAGMA journal_mode=WAL")
    holder.execute("BEGIN IMMEDIATE")
    mgr = BacktestJobManager(db)
    try:
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            mgr.conn  # noqa: B018
        assert mgr._conn is None
        with pytest.raises(sqlite3.ProgrammingError):
            opened[0].execute("SELECT 1")
    finally:
        holder.rollback()
        holder.close()

    columns = {str(r[1]) for r in mgr.conn.execute("PRAGMA table_info(sweep_results)")}
    mgr.close()
    assert "mtm_days" in columns
