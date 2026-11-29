"""Fixed-strategy exactness proof (CLAUDE.md § Verification Rules).

Runs one NTScreeningRunner eval of strategy 239 on BTCUSDT 2024-01-01..2026-03-17
and compares against the recorded baseline. Exit 0 = bit-identical, 1 = drift.

With ``--validation-multi`` it additionally runs the two-symbol (BTCUSDT+ETHUSDT)
validation case through ValidationRunner on a throwaway ``sqlite3`` backup of the
state DB and asserts its five metrics. The default run stays screening-only.

Run from the tree under test (in a worktree: PYTHONPATH=$PWD .venv/bin/python ...):
    .venv/bin/python scripts/agents/exactness_239.py
    .venv/bin/python scripts/agents/exactness_239.py --validation-multi
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from vibe_quant.db.schema import init_schema
from vibe_quant.dsl.parser import validate_strategy_dict
from vibe_quant.fees import FeeSchedule
from vibe_quant.screening.nt_runner import NTScreeningRunner
from vibe_quant.screening.pipeline import _dsl_to_dict
from vibe_quant.validation.runner import ValidationRunner

if TYPE_CHECKING:
    from collections.abc import Mapping

    from vibe_quant.dsl.schema import StrategyDSL
    from vibe_quant.metrics import PerformanceMetrics

# Baseline since the 2026-11-03 costed-sizing break (vibe-quant-q3eq5.2: strategies size and
# margin-check on NT balance minus modeled funding + slippage); was 0.7974716442710239/67.
# A re-pin is logged in docs/claude/discovery.md#comparability-breaks.
EXPECTED_SHARPE = 0.8004025908124951
EXPECTED_TRADES = 67
EXPECTED_TOTAL_RETURN = 0.16033190373604106
EXPECTED_PROFIT_FACTOR = 1.6395342752619133
EXPECTED_MAX_DRAWDOWN = 0.05714008057338487

# Two-symbol validation baseline (--validation-multi). Re-pinned 2026-11-03 (declared break,
# vibe-quant-q3eq5.2: costed sizing + causal slippage stats from primary bars before each fill).
VALIDATION_SYMBOLS = ["BTCUSDT", "ETHUSDT"]
VALIDATION_START = "2024-01-01"
VALIDATION_END = "2026-03-17"
EXPECTED_VALIDATION_MULTI = {
    "sharpe": 0.4936201617334757,
    "trades": 164,
    "return": 0.13541173651121502,
    "profit_factor": 1.1979894870367567,
    "max_drawdown": 0.11605034195383758,
}

# Data paths are resolved from this script's repo root so the proof runs from any cwd.
REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_PATH = REPO_ROOT / "data/catalog"
ARCHIVE_DB_PATH = REPO_ROOT / "data/archive/raw_data.db"


def _find_state_db() -> Path:
    # Worktrees have no data/state (single-writer DB): use the main checkout's, read-only.
    common = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO_ROOT,
    ).stdout.strip()
    return Path(common).parent / "data/state/vibe_quant.db"


def _metrics_checks(
    m: PerformanceMetrics, expected: Mapping[str, float | int]
) -> dict[str, tuple[float | int, float | int]]:
    return {
        name: (getattr(m, attr), want)
        for name, (attr, want) in {
            "sharpe": ("sharpe_ratio", expected["sharpe"]),
            "trades": ("total_trades", expected["trades"]),
            "return": ("total_return", expected["return"]),
            "profit_factor": ("profit_factor", expected["profit_factor"]),
            "max_drawdown": ("max_drawdown", expected["max_drawdown"]),
        }.items()
    }


def _report(
    label: str, m: PerformanceMetrics, checks: dict[str, tuple[float | int, float | int]]
) -> bool:
    ok = all(actual == expected for actual, expected in checks.values())
    print(
        f"{label}: sharpe={m.sharpe_ratio!r} trades={m.total_trades} "
        f"return={m.total_return!r} profit_factor={m.profit_factor!r} "
        f"max_drawdown={m.max_drawdown!r} -> {'IDENTICAL' if ok else 'DRIFT'}"
    )
    for name, (actual, expected) in checks.items():
        if actual != expected:
            print(f"  {name}: got {actual!r} expected {expected!r}")
    return ok


_METRIC_KEYS = ("sharpe", "trades", "return", "profit_factor", "max_drawdown")
_PIN_SECTIONS = ("screening", "validation_multi")


def load_declared_pins(path: Path) -> dict[str, dict[str, float | int]]:
    """A job's declared comparability-break pins: {"screening"|"validation_multi": {5 metrics}}.

    swarm-check passes the file during a declared break, so a maker whose numbers equal the
    break's new pins reads IDENTICAL instead of DRIFT (job 20261103-nbar-exit: every maker
    handed off `blocked` on the by-design drift). Fails closed: an unknown section, a section
    without all five metrics, or a non-numeric value is an error, never a partial override.
    """
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or not data or set(data) - set(_PIN_SECTIONS):
        raise ValueError(f"{path}: sections must be a non-empty subset of {_PIN_SECTIONS}")
    out: dict[str, dict[str, float | int]] = {}
    for section, metrics in data.items():
        if not isinstance(metrics, dict) or set(metrics) != set(_METRIC_KEYS):
            raise ValueError(f"{path}: {section} needs exactly {_METRIC_KEYS}")
        bad = [
            k for k, v in metrics.items() if isinstance(v, bool) or not isinstance(v, (int, float))
        ]
        if bad:
            raise ValueError(f"{path}: {section} non-numeric {bad}")
        out[section] = metrics
    return out


def _screening_checks(dsl: StrategyDSL, expected: Mapping[str, float | int] | None = None) -> bool:
    runner = NTScreeningRunner(
        _dsl_to_dict(dsl),
        ["BTCUSDT"],
        "2024-01-01",
        "2026-03-17",
        catalog_path=str(CATALOG_PATH),
        funding_archive_path=str(ARCHIVE_DB_PATH),
    )
    m = runner({})
    if expected is None:
        expected = {
            "sharpe": EXPECTED_SHARPE,
            "trades": EXPECTED_TRADES,
            "return": EXPECTED_TOTAL_RETURN,
            "profit_factor": EXPECTED_PROFIT_FACTOR,
            "max_drawdown": EXPECTED_MAX_DRAWDOWN,
        }
    return _report("screening", m, _metrics_checks(m, expected))


def _validation_multi_checks(
    source_db: Path, timeframe: str, expected: Mapping[str, float | int] = EXPECTED_VALIDATION_MULTI
) -> bool:
    tmpdir = Path(tempfile.mkdtemp(prefix="exactness-239-"))
    try:
        db = tmpdir / "v.db"
        src = sqlite3.connect(str(source_db))
        dst = sqlite3.connect(str(db))
        try:
            src.backup(dst)
        finally:
            dst.close()
            src.close()
        # Migrate the backup BEFORE the fixture row exists: the fixture is a NEW run, so
        # it must resolve the current default (BNB), not be stamped as a legacy no-BNB row
        # by v17 (S1). Without this the proof silently ran a fixture the migration turned
        # into a legacy row whenever the source DB was still v16, masking the default flip.
        migrated = sqlite3.connect(str(db))
        try:
            init_schema(migrated)
        finally:
            migrated.close()
        conn = sqlite3.connect(str(db))
        run_id = conn.execute(
            "INSERT INTO backtest_runs(strategy_id, run_mode, symbols, timeframe, "
            "start_date, end_date, parameters) VALUES (?,?,?,?,?,?,?)",
            (
                239,
                "validation",
                json.dumps(VALIDATION_SYMBOLS),
                timeframe,
                VALIDATION_START,
                VALIDATION_END,
                "{}",
            ),
        ).lastrowid
        assert run_id is not None
        conn.commit()
        conn.close()
        # ValidationRunner resolves catalog/archive paths relative to cwd.
        previous = Path.cwd()
        os.chdir(REPO_ROOT)
        runner = ValidationRunner(db_path=db, logs_path=tmpdir / "logs")
        try:
            m = runner.run(run_id)
        finally:
            runner.close()
            os.chdir(previous)
        _print_fee_schedule(db, run_id)
        return _report("validation-multi", m, _metrics_checks(m, expected))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _print_fee_schedule(db: Path, run_id: int) -> None:
    """Print the fixture's resolved fee basis, so a silent default flip is visible."""
    conn = sqlite3.connect(str(db))
    try:
        row = conn.execute(
            "SELECT parameters FROM backtest_runs WHERE id = ?", (run_id,)
        ).fetchone()
        notes = conn.execute(
            "SELECT notes FROM backtest_results WHERE run_id = ? ORDER BY id DESC LIMIT 1",
            (run_id,),
        ).fetchone()
    finally:
        conn.close()
    params = json.loads(row[0]) if row else {}
    schedule = FeeSchedule.from_params(params if isinstance(params, dict) else {})
    recorded = None
    if notes and notes[0]:
        try:
            recorded = json.loads(notes[0]).get("fee_schedule")
        except ValueError:
            recorded = None
    print(
        f"validation-multi fee: stored params {params} -> "
        f"taker {schedule.taker_rate} (notes.fee_schedule {recorded})"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validation-multi",
        action="store_true",
        help="also run the BTCUSDT+ETHUSDT validation case (slow) and assert its metrics",
    )
    parser.add_argument(
        "--expect",
        type=Path,
        default=None,
        help="declared comparability-break pins (JSON, see load_declared_pins) instead of the constants",
    )
    args = parser.parse_args(argv)
    pins = load_declared_pins(args.expect) if args.expect else {}
    if pins:
        print(f"expected: declared pins {args.expect} ({', '.join(sorted(pins))})")

    db = _find_state_db()
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    row = conn.execute("SELECT dsl_config FROM strategies WHERE id = ?", (239,)).fetchone()
    conn.close()
    if row is None:
        print("strategy 239 not found in data/state/vibe_quant.db")
        return 1
    dsl = validate_strategy_dict(json.loads(row[0]))

    ok = _screening_checks(dsl, pins.get("screening"))
    if args.validation_multi:
        ok = (
            _validation_multi_checks(
                db, dsl.timeframe, pins.get("validation_multi", EXPECTED_VALIDATION_MULTI)
            )
            and ok
        )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
