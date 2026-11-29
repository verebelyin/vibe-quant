"""``exactness_239.py --validation-multi`` fixture setup (S1).

The proof backs up the state DB, inserts a NEW validation run, then runs it. The backup
must be migrated BEFORE the fixture row exists: otherwise a source DB that is still v16
makes migration v17 stamp the fixture as a legacy no-BNB run, and the proof silently
skips the BNB default it is meant to pin.
"""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

from vibe_quant.db.schema import SCHEMA_SQL, init_schema
from vibe_quant.fees import FeeSchedule

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "agents" / "exactness_239.py"
_spec = importlib.util.spec_from_file_location("exactness_239_fixture", _SCRIPT)
assert _spec is not None and _spec.loader is not None
ex = importlib.util.module_from_spec(_spec)
sys.modules["exactness_239_fixture"] = ex
_spec.loader.exec_module(ex)


def _v16_source(path: Path) -> None:
    """A minimal v16 state DB with one strategy, as an operator source can be."""
    conn = sqlite3.connect(str(path))
    try:
        conn.executescript(SCHEMA_SQL)
        conn.execute(
            "INSERT INTO strategies(id, name, dsl_config) VALUES (?, ?, ?)",
            (239, "s239", json.dumps({"name": "s239"})),
        )
        conn.execute("PRAGMA user_version = 16")
        conn.commit()
    finally:
        conn.close()


def test_the_fixture_run_keeps_the_bnb_default_after_migration(tmp_path: Path) -> None:
    """The fixture inserted after the backup migrates is a NEW run, so it charges BNB.

    A no-bnb row would carry ``bnb_discount: false`` from migration v17; the migrated
    fixture must stay keyless, which resolves to the default schedule.
    """
    src = tmp_path / "source.db"
    _v16_source(src)
    db = tmp_path / "v.db"
    source_conn = sqlite3.connect(str(src))
    dest_conn = sqlite3.connect(str(db))
    try:
        source_conn.backup(dest_conn)
    finally:
        dest_conn.close()
        source_conn.close()

    migrated = sqlite3.connect(str(db))
    try:
        init_schema(migrated)
    finally:
        migrated.close()
    conn = sqlite3.connect(str(db))
    try:
        run_id = conn.execute(
            "INSERT INTO backtest_runs(strategy_id, run_mode, symbols, timeframe, "
            "start_date, end_date, parameters) VALUES (?,?,?,?,?,?,?)",
            (239, "validation", '["BTCUSDT"]', "4h", "2024-01-01", "2026-03-17", "{}"),
        ).lastrowid
        conn.commit()
        params = json.loads(
            conn.execute("SELECT parameters FROM backtest_runs WHERE id = ?", (run_id,)).fetchone()[
                0
            ]
        )
    finally:
        conn.close()

    assert params == {}
    assert FeeSchedule.from_params(params).bnb_discount is True
