"""Shared stubs for the overfitting runner tests."""

from __future__ import annotations

import json
import sqlite3
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


class NoTicks:
    """``ParentFillTicks`` stand-in: no tick set for any window."""

    def get(self, _start: str, _end: str) -> None:
        return None


def overfitting_db(tmp_path: Path) -> Path:
    """State DB with one strategy/run and three sweep rows for CLI + pipeline tests."""
    db_file = tmp_path / "test_cli.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        """
        CREATE TABLE strategies (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL UNIQUE,
            dsl_config JSON NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE backtest_runs (
            id INTEGER PRIMARY KEY,
            strategy_id INTEGER REFERENCES strategies(id),
            run_mode TEXT NOT NULL,
            symbols JSON NOT NULL,
            timeframe TEXT NOT NULL,
            start_date TEXT NOT NULL,
            end_date TEXT NOT NULL,
            parameters JSON NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE sweep_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER,
            parameters TEXT NOT NULL,
            sharpe_ratio REAL,
            sortino_ratio REAL,
            max_drawdown REAL,
            total_return REAL,
            profit_factor REAL,
            win_rate REAL,
            total_trades INTEGER,
            total_fees REAL,
            total_funding REAL,
            skewness REAL,
            kurtosis REAL,
            is_pareto_optimal BOOLEAN DEFAULT 0,
            passed_deflated_sharpe BOOLEAN,
            passed_walk_forward BOOLEAN,
            passed_purged_kfold BOOLEAN
        )
        """
    )
    conn.execute(
        "INSERT INTO strategies (id, name, dsl_config) VALUES (?, ?, ?)",
        (1, "test_strategy", "{}"),
    )
    conn.execute(
        "INSERT INTO backtest_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (1, 1, "screening", '["BTCUSDT"]', "1h", "2024-01-01", "2024-12-31", "{}"),
    )
    for i, (sharpe, ret) in enumerate([(2.5, 50.0), (1.5, 30.0), (0.5, 10.0)]):
        conn.execute(
            """INSERT INTO sweep_results
               (run_id, parameters, sharpe_ratio, total_return)
               VALUES (?, ?, ?, ?)""",
            (1, f'{{"period": {14 + i * 7}}}', sharpe, ret),
        )
    conn.commit()
    conn.close()
    return db_file


def seed_run_db(
    tmp_path: Path,
    *,
    symbols: tuple[str, ...] = ("BTCUSDT",),
    parameters: dict[str, object] | None = None,
    timeframe: str = "4h",
) -> Path:
    """Minimal state DB with a strategy + run 42 + its stored ``parameters``.

    Run 42 also carries the recorded-balance tables the WFA/CV runners read through
    ``launch_settings.parent_effective_balance`` (R11): no sweep rows and one recorded
    ``backtest_results.starting_balance`` of 1000.0, so reruns run at 1000 — the
    default the legacy-rerun tests were written against.
    """
    db = tmp_path / "state.db"
    conn = sqlite3.connect(str(db))
    conn.executescript(
        """
        CREATE TABLE strategies (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            dsl_config TEXT NOT NULL
        );
        CREATE TABLE backtest_runs (
            id INTEGER PRIMARY KEY,
            strategy_id INTEGER,
            symbols TEXT NOT NULL,
            timeframe TEXT,
            parameters JSON NOT NULL
        );
        CREATE TABLE sweep_results (
            id INTEGER PRIMARY KEY,
            run_id INTEGER,
            starting_balance REAL
        );
        CREATE TABLE backtest_results (
            id INTEGER PRIMARY KEY,
            run_id INTEGER,
            starting_balance REAL
        );
        """
    )
    dsl = {"name": "stub", "timeframe": timeframe, "indicators": {}}
    conn.execute(
        "INSERT INTO strategies (id, name, dsl_config) VALUES (?,?,?)",
        (1, "stub", json.dumps(dsl)),
    )
    conn.execute(
        "INSERT INTO backtest_runs (id, strategy_id, symbols, timeframe, parameters) "
        "VALUES (?,?,?,?,?)",
        (42, 1, json.dumps(list(symbols)), timeframe, json.dumps(parameters or {})),
    )
    conn.execute(
        "INSERT INTO backtest_results (run_id, starting_balance) VALUES (?,?)", (42, 1000.0)
    )
    conn.commit()
    conn.close()
    return db
