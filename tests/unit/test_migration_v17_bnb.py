"""Schema migration v17: legacy runs are stamped with the fee-default opt-out.

The fee default flipped to the BNB discount (user 2026-11-29, bd vibe-quant-ugazp), and
a run's stored parameters carry only off-default keys. A pre-existing run with no
``bnb_discount`` key ran WITHOUT the discount, so opening the DB stamps
``bnb_discount: false`` on it; afterwards a missing key always means the current
default. Rows whose parameters are not a JSON object are left untouched (their readers
already refuse them), an explicit value is kept, and the whole migration is a
``PRAGMA user_version`` gated no-op on a second open.
"""

from __future__ import annotations

import json
import sqlite3
from typing import TYPE_CHECKING

import pytest

from vibe_quant.db.connection import get_connection
from vibe_quant.db.schema import SCHEMA_SQL, init_schema
from vibe_quant.db.state_manager import StateManager
from vibe_quant.fees import FeeSchedule

if TYPE_CHECKING:
    from pathlib import Path

_LEGACY_NO_KEY = {"initial_balance": 1000, "leverage": 5}
_LEGACY_EXPLICIT_TRUE = {"initial_balance": 1000, "leverage": 5, "bnb_discount": True}
_LEGACY_EXPLICIT_FALSE = {"initial_balance": 1000, "bnb_discount": False}
_LEGACY_NON_OBJECT = "[1, 2, 3]"
#: The migration's PRAGMA user_version marker (read as a literal so this file imports
#: on a base that predates it: the behaviour, not the import, must be the red).
_USER_VERSION_V17 = 17


def _legacy_db(path: Path) -> None:
    """A DB written by the pre-flip code: only the base schema, user_version 0."""
    conn = get_connection(path)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.execute("INSERT INTO strategies (id, name, dsl_config) VALUES (1, 's', '{}')")
        for run_id, parameters in enumerate(
            [
                json.dumps(_LEGACY_NO_KEY),
                json.dumps(_LEGACY_EXPLICIT_TRUE),
                json.dumps(_LEGACY_EXPLICIT_FALSE),
                _LEGACY_NON_OBJECT,
            ],
            start=1,
        ):
            conn.execute(
                """INSERT INTO backtest_runs
                   (id, strategy_id, run_mode, symbols, timeframe, start_date, end_date, parameters)
                   VALUES (?, 1, 'validation', '["BTCUSDT"]', '4h', '2025-01-01',
                           '2025-06-01', ?)""",
                (run_id, parameters),
            )
        conn.commit()
    finally:
        conn.close()


def _raw_parameters(path: Path) -> dict[int, str]:
    conn = sqlite3.connect(path)
    try:
        return {
            int(run_id): raw
            for run_id, raw in conn.execute("SELECT id, parameters FROM backtest_runs")
        }
    finally:
        conn.close()


@pytest.fixture
def migrated(tmp_path: Path) -> Path:
    path = tmp_path / "legacy.db"
    _legacy_db(path)
    # Opening the connection is the production path that runs init_schema + migrations
    # (StateManager opens lazily on the first `.conn` access).
    state = StateManager(path)
    _ = state.conn
    state.close()
    return path


def test_legacy_row_reads_as_no_bnb(migrated: Path) -> None:
    """A pre-flip row with no key gets the opt-out, so it still means VIP0 without BNB."""
    raw = json.loads(_raw_parameters(migrated)[1])
    assert raw["bnb_discount"] is False
    assert FeeSchedule.from_params(raw).bnb_discount is False
    assert FeeSchedule.from_params(raw).taker_rate == FeeSchedule(bnb_discount=False).taker_rate


def test_explicit_values_are_kept(migrated: Path) -> None:
    """The stamp is the opt-out only: an explicit true stays true, an explicit false stays."""
    rows = _raw_parameters(migrated)
    assert json.loads(rows[2])["bnb_discount"] is True
    assert json.loads(rows[3])["bnb_discount"] is False


def test_non_object_parameters_are_untouched(migrated: Path) -> None:
    """A row whose parameters are not a JSON object is left byte-identical."""
    assert _raw_parameters(migrated)[4] == _LEGACY_NON_OBJECT


def test_key_order_is_preserved(migrated: Path) -> None:
    """The key is appended, so the legacy keys keep their order and the stamp lands last."""
    assert list(json.loads(_raw_parameters(migrated)[1])) == [
        "initial_balance",
        "leverage",
        "bnb_discount",
    ]


def test_rerun_is_a_no_op(migrated: Path) -> None:
    """A second open does not touch rows or the version: the migration is version-gated."""
    before = _raw_parameters(migrated)
    conn = get_connection(migrated)
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == _USER_VERSION_V17
        init_schema(conn)
        assert conn.execute("PRAGMA user_version").fetchone()[0] == _USER_VERSION_V17
    finally:
        conn.close()
    assert _raw_parameters(migrated) == before


def test_init_schema_stamps_a_plain_connection(tmp_path: Path) -> None:
    """init_schema itself (not only StateManager) applies the migration."""
    path = tmp_path / "plain.db"
    _legacy_db(path)
    conn = get_connection(path)
    try:
        init_schema(conn)
        rows = {
            int(run_id): raw
            for run_id, raw in conn.execute("SELECT id, parameters FROM backtest_runs")
        }
    finally:
        conn.close()
    assert json.loads(rows[1])["bnb_discount"] is False
    assert json.loads(rows[2])["bnb_discount"] is True
    assert rows[4] == _LEGACY_NON_OBJECT
