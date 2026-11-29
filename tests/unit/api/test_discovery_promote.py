"""Tests for discovery promote & replay endpoints."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator  # noqa: TCH003
from pathlib import Path  # noqa: TCH003

import pytest
from httpx import ASGITransport, AsyncClient

from vibe_quant.api.app import create_app
from vibe_quant.api.ws.manager import ConnectionManager
from vibe_quant.db.state_manager import StateManager
from vibe_quant.jobs.manager import BacktestJobManager


@pytest.fixture()
def tmp_db(tmp_path: Path) -> Path:
    return tmp_path / "test.db"


@pytest.fixture()
async def client(tmp_db: Path) -> AsyncIterator[tuple[AsyncClient, StateManager]]:
    app = create_app()
    state_mgr = StateManager(db_path=tmp_db)
    _ = state_mgr.conn

    job_mgr = BacktestJobManager(db_path=tmp_db)
    ws_mgr = ConnectionManager()
    await ws_mgr.start()

    app.state.state_manager = state_mgr
    app.state.job_manager = job_mgr
    app.state.ws_manager = ws_mgr

    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac, state_mgr

    await ws_mgr.stop()
    job_mgr.close()
    state_mgr.close()


def _create_discovery_run_with_results(
    state: StateManager,
    *,
    timeframe: str = "4h",
    symbols: list[str] | None = None,
    top_strategies: list[dict[str, object]] | None = None,
    notes_extra: dict[str, object] | None = None,
) -> int:
    """Create a completed discovery run with genome results in notes."""
    run_id = state.create_backtest_run(
        strategy_id=None,
        run_mode="discovery",
        symbols=symbols or ["BTCUSDT", "ETHUSDT"],
        timeframe=timeframe,
        start_date="2024-01-01",
        end_date="2025-01-01",
        parameters={"population": 20, "generations": 10},
    )
    state.update_backtest_run_status(run_id, "completed")

    # Insert discovery results with genome DSL
    genome_dsl = {
        "name": "ga_winner_1",
        "strategy_type": "momentum",
        "entry": {
            "conditions": [
                {"indicator": "RSI", "params": {"period": 14}, "operator": "<", "value": 30}
            ]
        },
        "exit": {
            "conditions": [
                {"indicator": "RSI", "params": {"period": 14}, "operator": ">", "value": 70}
            ]
        },
    }
    notes_payload: dict[str, object] = {
        "top_strategies": top_strategies
        or [
            {"dsl": genome_dsl, "score": 1.5, "trades": 42, "sharpe": 1.8},
            {
                "dsl": {**genome_dsl, "name": "ga_winner_2"},
                "score": 1.2,
                "trades": 30,
                "sharpe": 1.5,
            },
        ]
    }
    if notes_extra:
        notes_payload.update(notes_extra)

    notes = json.dumps(notes_payload)
    state.conn.execute(
        "INSERT INTO backtest_results (run_id, notes) VALUES (?, ?)",
        (run_id, notes),
    )
    state.conn.commit()
    return run_id


# --- Promote tests ---


async def test_promote_creates_strategy_and_launches_screening(
    client: tuple[AsyncClient, StateManager],
) -> None:
    ac, state = client
    run_id = _create_discovery_run_with_results(state)

    r = await ac.post(f"/api/discovery/results/{run_id}/promote/0")
    assert r.status_code == 201
    data = r.json()
    assert data["name"] == "ga_winner_1"
    assert data["mode"] == "screening"
    assert data["strategy_id"] >= 1
    assert data["run_id"] >= 1

    # Verify strategy was created in DB
    row = state.conn.execute(
        "SELECT name FROM strategies WHERE id = ?", (data["strategy_id"],)
    ).fetchone()
    assert row is not None
    assert row[0] == "ga_winner_1"

    # Verify backtest run was created
    bt_run = state.get_backtest_run(data["run_id"])
    assert bt_run is not None
    assert bt_run["run_mode"] == "screening"
    assert bt_run["strategy_id"] == data["strategy_id"]


async def test_promote_persists_description_and_strategy_type(
    client: tuple[AsyncClient, StateManager],
) -> None:
    """The promoted row keeps GA provenance and the genome's strategy_type."""
    ac, state = client
    run_id = _create_discovery_run_with_results(state)

    r = await ac.post(f"/api/discovery/results/{run_id}/promote/0")
    assert r.status_code == 201
    row = state.conn.execute(
        "SELECT description, strategy_type FROM strategies WHERE id = ?",
        (r.json()["strategy_id"],),
    ).fetchone()
    assert row is not None
    description, strategy_type = row[0], row[1]
    assert description is not None
    assert description.startswith(f"Discovered via GA run {run_id} #0")
    assert strategy_type == "momentum"


async def test_promote_with_validation_mode(client: tuple[AsyncClient, StateManager]) -> None:
    ac, state = client
    # Create a separate discovery run to avoid job conflicts
    run_id = _create_discovery_run_with_results(state)

    r = await ac.post(f"/api/discovery/results/{run_id}/promote/0?mode=validation")
    if r.status_code != 201:
        # Debug: print response detail
        pytest.fail(f"Expected 201, got {r.status_code}: {r.text}")
    assert r.json()["mode"] == "validation"


async def test_promote_reuses_existing_strategy(client: tuple[AsyncClient, StateManager]) -> None:
    ac, state = client
    run_id = _create_discovery_run_with_results(state)

    # First promote creates the strategy
    r1 = await ac.post(f"/api/discovery/results/{run_id}/promote/0")
    assert r1.status_code == 201
    sid1 = r1.json()["strategy_id"]

    # Second promote reuses same strategy
    r2 = await ac.post(f"/api/discovery/results/{run_id}/promote/0")
    assert r2.status_code == 201
    assert r2.json()["strategy_id"] == sid1


async def test_promote_invalid_index(client: tuple[AsyncClient, StateManager]) -> None:
    ac, state = client
    run_id = _create_discovery_run_with_results(state)

    r = await ac.post(f"/api/discovery/results/{run_id}/promote/99")
    assert r.status_code == 404


async def test_promote_invalid_mode(client: tuple[AsyncClient, StateManager]) -> None:
    ac, state = client
    run_id = _create_discovery_run_with_results(state)

    r = await ac.post(f"/api/discovery/results/{run_id}/promote/0?mode=invalid")
    assert r.status_code == 400


async def test_promote_non_discovery_run(client: tuple[AsyncClient, StateManager]) -> None:
    ac, state = client
    # Create a strategy first to satisfy FK constraint
    cursor = state.conn.execute(
        "INSERT INTO strategies (name, description, dsl_config, strategy_type) VALUES (?, ?, ?, ?)",
        ("test_strat", "test", "{}", "momentum"),
    )
    state.conn.commit()
    sid = cursor.lastrowid
    run_id = state.create_backtest_run(
        strategy_id=sid,
        run_mode="screening",
        symbols=["BTCUSDT"],
        timeframe="4h",
        start_date="2024-01-01",
        end_date="2025-01-01",
        parameters={},
    )
    r = await ac.post(f"/api/discovery/results/{run_id}/promote/0")
    assert r.status_code == 400


async def test_promote_blocks_1m_short_without_opposing_regime_pass(
    client: tuple[AsyncClient, StateManager],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ac, state = client
    short_entry = {
        "dsl": {
            "name": "ga_short_1m",
            "strategy_type": "momentum",
            "entry_conditions": {"short": ["rsi_entry < 30"]},
            "exit_conditions": {"short": ["rsi_exit > 70"]},
        },
        "chromosome": {"direction": "short"},
        "score": 2.4,
        "trades": 50,
        "sharpe": 2.1,
        "cross_window": {
            "windows_passed": 1,
            "total_windows": 2,
            "passed": False,
            "windows": [
                {"sharpe": 2.1, "return_pct": 0.18, "trades": 50},
                {"sharpe": -1.2, "return_pct": -0.09, "trades": 41},
            ],
        },
    }
    run_id = _create_discovery_run_with_results(
        state,
        timeframe="1m",
        symbols=["BTCUSDT"],
        top_strategies=[short_entry],
        notes_extra={"cross_window_months": [1, 3], "cross_window_min_sharpe": 0.5},
    )

    monkeypatch.setattr(
        "vibe_quant.discovery.gate_chain.window_regime_sign",
        lambda _symbol, start, _end: -1 if start == "2024-01-01" else 1,
    )

    r = await ac.post(f"/api/discovery/results/{run_id}/promote/0")
    assert r.status_code == 409
    assert "opposing-regime cross-window validation" in r.json()["detail"]


async def test_promote_allows_1m_short_with_opposing_regime_pass(
    client: tuple[AsyncClient, StateManager],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ac, state = client
    short_entry = {
        "dsl": {
            "name": "ga_short_1m_pass",
            "strategy_type": "momentum",
            "entry_conditions": {"short": ["rsi_entry < 30"]},
            "exit_conditions": {"short": ["rsi_exit > 70"]},
        },
        "chromosome": {"direction": "short"},
        "score": 2.7,
        "trades": 48,
        "sharpe": 2.3,
        "cross_window": {
            "windows_passed": 2,
            "total_windows": 2,
            "passed": True,
            "windows": [
                {"sharpe": 2.3, "return_pct": 0.16, "trades": 48},
                {"sharpe": 0.9, "return_pct": 0.04, "trades": 35},
            ],
        },
    }
    run_id = _create_discovery_run_with_results(
        state,
        timeframe="1m",
        symbols=["BTCUSDT"],
        top_strategies=[short_entry],
        notes_extra={"cross_window_months": [1, 3], "cross_window_min_sharpe": 0.5},
    )

    monkeypatch.setattr(
        "vibe_quant.discovery.gate_chain.window_regime_sign",
        lambda _symbol, start, _end: -1 if start == "2024-01-01" else 1,
    )

    r = await ac.post(f"/api/discovery/results/{run_id}/promote/0")
    assert r.status_code == 201
    assert r.json()["name"] == "ga_short_1m_pass"


# --- Replay tests ---


async def test_replay_creates_run_with_dsl_override(
    client: tuple[AsyncClient, StateManager],
) -> None:
    ac, state = client
    run_id = _create_discovery_run_with_results(state)

    r = await ac.post(f"/api/discovery/results/{run_id}/replay/0")
    assert r.status_code == 201
    data = r.json()
    assert data["original_run_id"] == run_id
    assert data["replay_run_id"] >= 1

    # Verify backtest run has dsl_override in parameters
    bt_run = state.get_backtest_run(data["replay_run_id"])
    assert bt_run is not None
    assert bt_run["run_mode"] == "screening"
    assert bt_run["strategy_id"] is None
    params = bt_run.get("parameters", {})
    if isinstance(params, str):
        params = json.loads(params)
    assert "dsl_override" in params


async def test_replay_metrics_note_absent_for_single_window(
    client: tuple[AsyncClient, StateManager],
) -> None:
    """No eval_windows (or 1) — replay metrics comparable, no note."""
    ac, state = client
    run_id = _create_discovery_run_with_results(state)

    r = await ac.post(f"/api/discovery/results/{run_id}/replay/0")
    assert r.status_code == 201
    assert r.json()["metrics_note"] is None


async def test_replay_metrics_note_for_multi_window_fitness(
    client: tuple[AsyncClient, StateManager],
) -> None:
    """eval_windows > 1 — stored fitness is worst-of-N, replay is full-window."""
    ac, state = client
    run_id = _create_discovery_run_with_results(state)
    state.conn.execute(
        "UPDATE backtest_runs SET parameters = ? WHERE id = ?",
        (json.dumps({"population": 20, "generations": 10, "eval_windows": 3}), run_id),
    )
    state.conn.commit()

    r = await ac.post(f"/api/discovery/results/{run_id}/replay/0")
    assert r.status_code == 201
    note = r.json()["metrics_note"]
    assert note is not None
    assert "worst-of-3" in note

    bt_run = state.get_backtest_run(r.json()["replay_run_id"])
    assert bt_run is not None
    params = bt_run.get("parameters", {})
    if isinstance(params, str):
        params = json.loads(params)
    assert "worst-of-3" in str(params.get("replay_note"))


async def test_replay_invalid_index(client: tuple[AsyncClient, StateManager]) -> None:
    ac, state = client
    run_id = _create_discovery_run_with_results(state)

    r = await ac.post(f"/api/discovery/results/{run_id}/replay/99")
    assert r.status_code == 404


async def test_replay_not_found(client: tuple[AsyncClient, StateManager]) -> None:
    ac, _ = client
    r = await ac.post("/api/discovery/results/9999/replay/0")
    assert r.status_code == 404


# --- Screening CLI dsl_override ---


def test_screening_cmd_run_with_dsl_override(tmp_path: Path) -> None:
    """Verify screening CLI accepts dsl_override in run parameters."""
    from vibe_quant.db.state_manager import StateManager

    db_path = tmp_path / "test.db"
    state = StateManager(db_path=db_path)
    _ = state.conn

    dsl_config = {
        "name": "test_replay",
        "strategy_type": "momentum",
        "entry": {
            "conditions": [
                {"indicator": "RSI", "params": {"period": 14}, "operator": "<", "value": 30}
            ]
        },
        "exit": {
            "conditions": [
                {"indicator": "RSI", "params": {"period": 14}, "operator": ">", "value": 70}
            ]
        },
    }

    run_id = state.create_backtest_run(
        strategy_id=None,
        run_mode="screening",
        symbols=["BTCUSDT"],
        timeframe="4h",
        start_date="2024-01-01",
        end_date="2025-01-01",
        parameters={"dsl_override": dsl_config},
    )

    # Verify the run was created with dsl_override
    run = state.get_backtest_run(run_id)
    assert run is not None
    params = run.get("parameters", {})
    if isinstance(params, str):
        import json

        params = json.loads(params)
    assert "dsl_override" in params

    state.close()


# --- promote by DSL content, validate on holdout (regression: vibe-quant-e70tl.1) ---


def _genome_dsl(name: str, threshold: int) -> dict[str, object]:
    return {
        "name": name,
        "timeframe": "4h",
        "indicators": {"rsi_entry_0": {"type": "RSI", "period": 14}},
        "entry_conditions": {"long": [f"rsi_entry_0 < {threshold}"]},
        "exit_conditions": {"long": ["rsi_entry_0 > 70"]},
        "stop_loss": {"type": "fixed_pct", "percent": 2.0},
        "take_profit": {"type": "fixed_pct", "percent": 4.0},
    }


def _stored_dsl(state: StateManager, strategy_id: int) -> dict[str, object]:
    row = state.conn.execute(
        "SELECT dsl_config FROM strategies WHERE id = ?", (strategy_id,)
    ).fetchone()
    assert row is not None
    loaded: dict[str, object] = json.loads(row[0])
    return loaded


async def test_promote_same_name_different_dsl_creates_new_strategy(
    client: tuple[AsyncClient, StateManager],
) -> None:
    """#0 (elite) and #2 (its mutant) share genome_<uid> -> #2 must get its OWN row."""
    ac, state = client
    run_id = _create_discovery_run_with_results(
        state,
        top_strategies=[
            {"dsl": _genome_dsl("genome_abc123", 30), "score": 0.9},
            {"dsl": _genome_dsl("genome_other", 25), "score": 0.8},
            {"dsl": _genome_dsl("genome_abc123", 35), "score": 0.7},
        ],
    )

    r0 = await ac.post(f"/api/discovery/results/{run_id}/promote/0")
    r2 = await ac.post(f"/api/discovery/results/{run_id}/promote/2")
    assert r0.status_code == 201 and r2.status_code == 201
    sid0, sid2 = r0.json()["strategy_id"], r2.json()["strategy_id"]
    assert sid0 != sid2
    assert r2.json()["name"] == "genome_abc123_2"

    stored2 = _stored_dsl(state, sid2)
    expected2 = _genome_dsl("genome_abc123", 35)
    assert {k: v for k, v in stored2.items() if k != "name"} == {
        k: v for k, v in expected2.items() if k != "name"
    }
    assert stored2["name"] == "genome_abc123_2"
    # #0's row still holds #0's DSL
    assert _stored_dsl(state, sid0)["entry_conditions"] == {"long": ["rsi_entry_0 < 30"]}


async def test_promote_same_genome_twice_is_idempotent(
    client: tuple[AsyncClient, StateManager],
) -> None:
    ac, state = client
    run_id = _create_discovery_run_with_results(
        state,
        top_strategies=[{"dsl": _genome_dsl("genome_x1", 30), "score": 0.9}],
    )
    r1 = await ac.post(f"/api/discovery/results/{run_id}/promote/0")
    r2 = await ac.post(f"/api/discovery/results/{run_id}/promote/0")
    assert r1.json()["strategy_id"] == r2.json()["strategy_id"]
    (count,) = state.conn.execute(
        "SELECT COUNT(*) FROM strategies WHERE name LIKE 'genome_x1%'"
    ).fetchone()
    assert count == 1


async def test_export_matches_by_dsl_not_name(
    client: tuple[AsyncClient, StateManager],
) -> None:
    ac, state = client
    run_id = _create_discovery_run_with_results(
        state,
        top_strategies=[
            {"dsl": _genome_dsl("genome_dup", 30), "score": 0.9},
            {"dsl": _genome_dsl("genome_dup", 40), "score": 0.8},
        ],
    )
    e0 = await ac.post(f"/api/discovery/results/{run_id}/export/0")
    e1 = await ac.post(f"/api/discovery/results/{run_id}/export/1")
    e0_again = await ac.post(f"/api/discovery/results/{run_id}/export/0")
    assert e0.json()["status"] == "created"
    assert e1.json()["status"] == "created"
    assert e1.json()["strategy_id"] != e0.json()["strategy_id"]
    assert e0_again.json() == {**e0.json(), "status": "exists"}


async def test_promote_validation_uses_holdout_range_by_default(
    client: tuple[AsyncClient, StateManager],
) -> None:
    ac, state = client
    run_id = _create_discovery_run_with_results(
        state,
        top_strategies=[{"dsl": _genome_dsl("genome_h1", 30), "score": 0.9}],
        notes_extra={
            "train_dates": ["2024-01-01", "2024-10-19"],
            "holdout_dates": ["2024-10-19", "2025-01-01"],
        },
    )
    r = await ac.post(f"/api/discovery/results/{run_id}/promote/0?mode=validation")
    assert r.status_code == 201
    data = r.json()
    assert data["date_range"] == "holdout"
    assert (data["start_date"], data["end_date"]) == ("2024-10-19", "2025-01-01")
    bt_run = state.get_backtest_run(data["run_id"])
    assert bt_run is not None
    assert (bt_run["start_date"], bt_run["end_date"]) == ("2024-10-19", "2025-01-01")
    params = bt_run["parameters"]
    if isinstance(params, str):
        params = json.loads(params)
    assert params["promote_source"]["date_range"] == "holdout"


async def test_promote_validation_full_range_is_explicit_opt_in(
    client: tuple[AsyncClient, StateManager],
) -> None:
    ac, state = client
    run_id = _create_discovery_run_with_results(
        state,
        top_strategies=[{"dsl": _genome_dsl("genome_h2", 30), "score": 0.9}],
        notes_extra={"holdout_dates": ["2024-10-19", "2025-01-01"]},
    )
    r = await ac.post(
        f"/api/discovery/results/{run_id}/promote/0?mode=validation&validation_range=full"
    )
    assert r.status_code == 201
    assert r.json()["date_range"] == "full"
    assert (r.json()["start_date"], r.json()["end_date"]) == ("2024-01-01", "2025-01-01")
    bad = await ac.post(
        f"/api/discovery/results/{run_id}/promote/0?mode=validation&validation_range=x"
    )
    assert bad.status_code == 400


async def test_promote_validation_without_holdout_uses_full_range(
    client: tuple[AsyncClient, StateManager],
) -> None:
    ac, state = client
    run_id = _create_discovery_run_with_results(
        state,
        top_strategies=[{"dsl": _genome_dsl("genome_h3", 30), "score": 0.9}],
    )
    r = await ac.post(f"/api/discovery/results/{run_id}/promote/0?mode=validation")
    assert r.status_code == 201
    assert r.json()["date_range"] == "full"


async def test_regime_gate_uses_persisted_window_dates_and_blocks_neutral_base(
    client: tuple[AsyncClient, StateManager],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """New-format cross-window payload (shifted windows only, with dates).

    A neutral base regime no longer waves a 1m short through: it needs a pass
    on a BULL window (adverse for shorts).
    """
    ac, state = client
    entry = {
        "dsl": _genome_dsl("genome_short1m", 30),
        "chromosome": {"direction": "short"},
        "score": 1.0,
        "cross_window": {
            "windows_passed": 1,
            "total_windows": 1,
            "passed": True,
            "windows": [
                {
                    "sharpe": 1.2,
                    "return_pct": 0.05,
                    "trades": 40,
                    "offset_months": 1,
                    "dates": ["2024-02-01", "2024-10-19"],
                },
            ],
        },
    }
    run_id = _create_discovery_run_with_results(
        state,
        timeframe="1m",
        symbols=["BTCUSDT"],
        top_strategies=[entry],
        notes_extra={
            "cross_window_months": [1],
            "train_dates": ["2024-01-01", "2024-10-19"],
        },
    )
    seen: list[tuple[str, str]] = []

    def neutral_base_bear_window(_s: str, start: str, end: str) -> int:
        seen.append((start, end))
        return 0 if start == "2024-01-01" else -1

    monkeypatch.setattr(
        "vibe_quant.discovery.gate_chain.window_regime_sign",
        neutral_base_bear_window,
    )
    r = await ac.post(f"/api/discovery/results/{run_id}/promote/0")
    assert r.status_code == 409
    # base = TRAIN range, shifted window = its persisted dates
    assert seen == [("2024-01-01", "2024-10-19"), ("2024-02-01", "2024-10-19")]

    monkeypatch.setattr(
        "vibe_quant.discovery.gate_chain.window_regime_sign",
        lambda _s, start, _e: 0 if start == "2024-01-01" else 1,
    )
    r_ok = await ac.post(f"/api/discovery/results/{run_id}/promote/0")
    assert r_ok.status_code == 201


async def test_launch_defaults_to_holdout_and_passes_explicit_zero(
    client: tuple[AsyncClient, StateManager],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ac, _state = client
    commands: list[list[str]] = []

    def fake_start_job(
        self: object, run_id: int, job_type: str, command: list[str], **_: object
    ) -> int:
        commands.append(command)
        return 4242

    monkeypatch.setattr(BacktestJobManager, "start_job", fake_start_job)
    await ac.post("/api/discovery/launch", json={})
    await ac.post("/api/discovery/launch", json={"train_test_split": 0})
    assert len(commands) == 2
    i0 = commands[0].index("--train-test-split")
    assert commands[0][i0 + 1] == "0.8"
    i1 = commands[1].index("--train-test-split")
    assert commands[1][i1 + 1] == "0.0"


async def test_promote_without_strategy_type_defaults_to_momentum(
    client: tuple[AsyncClient, StateManager],
) -> None:
    """Genome DSL with no strategy_type -> row gets the router default 'momentum'."""
    ac, state = client
    dsl = _genome_dsl("genome_nostype", 30)
    assert "strategy_type" not in dsl
    run_id = _create_discovery_run_with_results(
        state,
        top_strategies=[{"dsl": dsl, "score": 0.9}],
    )
    r = await ac.post(f"/api/discovery/results/{run_id}/promote/0")
    assert r.status_code == 201
    row = state.conn.execute(
        "SELECT strategy_type FROM strategies WHERE id = ?",
        (r.json()["strategy_id"],),
    ).fetchone()
    assert row is not None
    assert row[0] == "momentum"


# --- Fee schedule inheritance ---


def _popen_patches():
    from unittest.mock import patch

    return (
        patch("subprocess.Popen"),
        patch("vibe_quant.jobs.manager.BacktestJobManager.is_process_alive", return_value=True),
    )


_BNB_NOTES = {"fee_schedule": {"fee_tier": "VIP0", "bnb_discount": True}}
_TIER_NOTES = {"fee_schedule": {"fee_tier": "VIP0", "bnb_discount": False}}


@pytest.mark.parametrize("mode", ["screening", "validation"])
async def test_promote_inherits_bnb_schedule_from_discovery_notes(
    client: tuple[AsyncClient, StateManager], mode: str
) -> None:
    """A BNB discovery run's promoted child is judged at the SAME BNB schedule."""
    ac, state = client
    run_id = _create_discovery_run_with_results(state, notes_extra=_BNB_NOTES)
    popen, alive = _popen_patches()
    with popen as mock_popen, alive:
        mock_popen.return_value.pid = 4242
        r = await ac.post(f"/api/discovery/results/{run_id}/promote/0?mode={mode}")
    assert r.status_code == 201, r.text
    child = state.get_backtest_run(r.json()["run_id"])
    assert child is not None
    # The default schedule stores no fee key (a missing key means BNB).
    assert "bnb_discount" not in child["parameters"]
    assert "fee_tier" not in child["parameters"]  # VIP0 is never stored (R21)
    assert child["parameters"]["promote_source"]["fee_schedule_source"] == "discovery_notes"


async def test_promote_opt_out_schedule_stores_the_opt_out(
    client: tuple[AsyncClient, StateManager],
) -> None:
    ac, state = client
    run_id = _create_discovery_run_with_results(state, notes_extra=_TIER_NOTES)
    popen, alive = _popen_patches()
    with popen as mock_popen, alive:
        mock_popen.return_value.pid = 4242
        r = await ac.post(f"/api/discovery/results/{run_id}/promote/0")
    assert r.status_code == 201, r.text
    child = state.get_backtest_run(r.json()["run_id"])
    assert child is not None
    assert child["parameters"]["bnb_discount"] is False
    assert "fee_tier" not in child["parameters"]
    assert child["parameters"]["promote_source"]["fee_schedule_source"] == "discovery_notes"


async def test_promote_legacy_run_without_schedule_is_no_bnb_and_says_so(
    client: tuple[AsyncClient, StateManager],
) -> None:
    ac, state = client
    run_id = _create_discovery_run_with_results(state)  # no notes.fee_schedule
    popen, alive = _popen_patches()
    with popen as mock_popen, alive:
        mock_popen.return_value.pid = 4242
        r = await ac.post(f"/api/discovery/results/{run_id}/promote/0")
    assert r.status_code == 201, r.text
    child = state.get_backtest_run(r.json()["run_id"])
    assert child is not None
    assert child["parameters"]["bnb_discount"] is False
    assert child["parameters"]["promote_source"]["fee_schedule_source"] == "legacy_default_vip0"


async def test_promote_rejects_corrupt_recorded_schedule(
    client: tuple[AsyncClient, StateManager],
) -> None:
    """Fail closed: a recorded schedule we cannot parse must not fall back to VIP0."""
    ac, state = client
    run_id = _create_discovery_run_with_results(
        state, notes_extra={"fee_schedule": {"fee_tier": "VIP9", "bnb_discount": True}}
    )
    popen, alive = _popen_patches()
    with popen, alive:
        r = await ac.post(f"/api/discovery/results/{run_id}/promote/0")
    assert r.status_code == 409, r.text
    assert "fee_schedule" in r.json()["detail"]


def _table_counts(state: StateManager) -> tuple[int, int]:
    strategies = state.conn.execute("SELECT COUNT(*) FROM strategies").fetchone()[0]
    runs = state.conn.execute("SELECT COUNT(*) FROM backtest_runs").fetchone()[0]
    return int(strategies), int(runs)


@pytest.mark.parametrize(
    ("notes_extra", "key"),
    [
        ({"fee_schedule": {"fee_tier": "VIP9", "bnb_discount": True}}, "fee_schedule"),
        ({"liquidation": "junk"}, "liquidation"),
    ],
    ids=["unreadable-fee", "unreadable-liquidation"],
)
async def test_promote_unreadable_parent_notes_creates_no_strategy_row(
    client: tuple[AsyncClient, StateManager],
    notes_extra: dict[str, object],
    key: str,
) -> None:
    """D1: a fail-closed 409 on parent notes must not leak a strategies row.

    Resolving the inherited fee/liquidation notes happens BEFORE
    ``_find_or_create_discovered_strategy``, so an unreadable parent note
    leaves the DB exactly as it was.
    """
    ac, state = client
    run_id = _create_discovery_run_with_results(state, notes_extra=notes_extra)
    before = _table_counts(state)

    popen, alive = _popen_patches()
    with popen, alive:
        r = await ac.post(f"/api/discovery/results/{run_id}/promote/0")

    assert r.status_code == 409, r.text
    assert f"discovery run {run_id} has an unreadable notes.{key}" in r.json()["detail"]
    assert _table_counts(state) == before


_CORRUPT_FEE_PARAMS: dict[str, object] = {"fee_tier": "VIP9", "bnb_discount": True}
_CORRUPT_FEE_NOTES: dict[str, object] = {"fee_schedule": _CORRUPT_FEE_PARAMS}


@pytest.mark.parametrize("endpoint", ["promote/0", "replay/0"])
async def test_corrupt_fee_schedule_rejected_with_full_detail_and_no_rows(
    client: tuple[AsyncClient, StateManager], endpoint: str
) -> None:
    """Promote AND replay fail closed on an unreadable parent fee_schedule.

    Both resolve the parent's fee / liquidation / sizing child params BEFORE the
    row-creating call, so the 409 carries the same full detail text the promote
    endpoint pins and leaves the strategies and backtest_runs counts untouched.
    """
    from vibe_quant.fees import FeeSchedule

    ac, state = client
    run_id = _create_discovery_run_with_results(state, notes_extra=_CORRUPT_FEE_NOTES)
    before = _table_counts(state)

    with pytest.raises(ValueError) as excinfo:
        FeeSchedule.from_params(_CORRUPT_FEE_PARAMS)
    expected = f"discovery run {run_id} has an unreadable notes.fee_schedule: {excinfo.value}"

    popen, alive = _popen_patches()
    with popen, alive:
        r = await ac.post(f"/api/discovery/results/{run_id}/{endpoint}")

    assert r.status_code == 409, r.text
    detail = r.json()["detail"]
    assert detail.startswith(f"discovery run {run_id} has an unreadable notes.fee_schedule: ")
    assert detail == expected
    assert _table_counts(state) == before


async def test_replay_inherits_bnb_schedule_from_discovery_notes(
    client: tuple[AsyncClient, StateManager],
) -> None:
    ac, state = client
    run_id = _create_discovery_run_with_results(state, notes_extra=_BNB_NOTES)
    popen, alive = _popen_patches()
    with popen as mock_popen, alive:
        mock_popen.return_value.pid = 4242
        r = await ac.post(f"/api/discovery/results/{run_id}/replay/0")
    assert r.status_code == 201, r.text
    child = state.get_backtest_run(r.json()["replay_run_id"])
    assert child is not None
    # The default schedule stores no fee key (a missing key means BNB).
    assert "bnb_discount" not in child["parameters"]
    assert "fee_tier" not in child["parameters"]  # VIP0 is never stored (R21)
    assert child["parameters"]["fee_schedule_source"] == "discovery_notes"


async def test_replay_legacy_run_is_no_bnb_and_says_so(
    client: tuple[AsyncClient, StateManager],
) -> None:
    ac, state = client
    run_id = _create_discovery_run_with_results(state)
    popen, alive = _popen_patches()
    with popen as mock_popen, alive:
        mock_popen.return_value.pid = 4242
        r = await ac.post(f"/api/discovery/results/{run_id}/replay/0")
    assert r.status_code == 201, r.text
    child = state.get_backtest_run(r.json()["replay_run_id"])
    assert child is not None
    assert child["parameters"]["bnb_discount"] is False
    assert child["parameters"]["fee_schedule_source"] == "legacy_default_vip0"


# --- The 1m opposing-regime gate follows the SHORT SIDE of the
# --- entry, not only direction=short -----------------------------------------
#
# A direction=both chromosome now carries its own short_* genes (T1-T3), so it
# CAN short and must clear the gate (R23/R26). Legacy both champions stored
# IDENTICAL long/short entry conditions and the engine resolves that same-bar
# tie LONG (R24/R26b) -> long-only, exempt.


def _predicate_trades_short(entry: dict[str, object]) -> bool:
    """Call the shipped predicate lazily (the base has no such symbol -> red run)."""
    from vibe_quant.discovery.gate_chain import entry_trades_short

    return entry_trades_short(entry)


_OWN_SHORT_SIDES: dict[str, object] = {
    "long": ["rsi_entry_0 < 30"],
    "short": ["rsi_short_entry_0 > 70"],
}

_LEGACY_IDENTICAL_SIDES: dict[str, object] = {
    "long": ["rsi_entry_0 < 30"],
    "short": ["rsi_entry_0 < 30"],
}

_CROSS_WINDOW_NOTES: dict[str, object] = {
    "cross_window_months": [1, 3],
    "cross_window_min_sharpe": 0.5,
}


def _both_champion(
    sides: dict[str, object],
    cross_window: dict[str, object] | None,
    *,
    name: str = "ga_both_1m",
) -> dict[str, object]:
    """A direction=both 1m champion entry with its own long and short sides."""
    entry: dict[str, object] = {
        "dsl": {
            "name": name,
            "strategy_type": "momentum",
            "indicators": {
                "rsi_entry_0": {"type": "RSI", "period": 14},
                "rsi_short_entry_0": {"type": "RSI", "period": 14},
            },
            "entry_conditions": sides,
            "exit_conditions": {
                "long": ["rsi_exit_0 > 70"],
                "short": ["rsi_short_exit_0 < 40"],
            },
        },
        "chromosome": {"direction": "both"},
        "score": 1.9,
        "trades": 60,
        "sharpe": 1.7,
    }
    if cross_window is not None:
        entry["cross_window"] = cross_window
    return entry


def _cross_window(
    shifted_sharpe: float, shifted_return_pct: float, *, passed: bool
) -> dict[str, object]:
    """Legacy cross-window payload: slot 0 in-sample, slot 1 the +1-month window."""
    return {
        "windows_passed": 1 if passed else 0,
        "total_windows": 1,
        "passed": passed,
        "windows": [
            {"sharpe": 1.7, "return_pct": 0.11, "trades": 60},
            {"sharpe": shifted_sharpe, "return_pct": shifted_return_pct, "trades": 41},
        ],
    }


def _patch_adverse_regime(monkeypatch: pytest.MonkeyPatch) -> None:
    """Base window bear (-1), every shifted window bull (+1) = adverse for shorts."""
    monkeypatch.setattr(
        "vibe_quant.discovery.gate_chain.window_regime_sign",
        lambda _symbol, start, _end: -1 if start == "2024-01-01" else 1,
    )


def test_predicate_short_chromosome_trades_short() -> None:
    """G1: direction=short -> gated (unchanged)."""
    assert _predicate_trades_short({"chromosome": {"direction": "short"}}) is True


def test_predicate_long_chromosome_is_exempt() -> None:
    """G2: direction=long -> exempt (unchanged), short conditions or not."""
    entry = {
        "chromosome": {"direction": "long"},
        "dsl": {"entry_conditions": {"short": ["rsi_short_entry_0 > 70"]}},
    }
    assert _predicate_trades_short(entry) is False


def test_predicate_both_with_its_own_short_side_trades_short() -> None:
    """G3: a new both genome names its indicators *_short_entry_* -> different sides."""
    entry = {"chromosome": {"direction": "both"}, "dsl": {"entry_conditions": _OWN_SHORT_SIDES}}
    assert _predicate_trades_short(entry) is True


def test_predicate_both_with_dead_long_side_trades_short() -> None:
    """G3 (R23): a both genome with no long conditions trades its short rule."""
    entry = {
        "chromosome": {"direction": "both"},
        "dsl": {"entry_conditions": {"short": ["rsi_short_entry_0 > 70"]}},
    }
    assert _predicate_trades_short(entry) is True


def test_predicate_both_with_identical_sides_is_exempt() -> None:
    """G4 (R26b): identical long/short conditions -> the tie resolves LONG."""
    entry = {
        "chromosome": {"direction": "both"},
        "dsl": {"entry_conditions": _LEGACY_IDENTICAL_SIDES},
    }
    assert _predicate_trades_short(entry) is False


@pytest.mark.parametrize(
    "dsl",
    [
        "not-a-dict",
        {"name": "ga_both_1m"},
        {"name": "ga_both_1m", "entry_conditions": "junk"},
        {"name": "ga_both_1m", "entry_conditions": ["rsi_short_entry_0 > 70"]},
    ],
    ids=["dsl-not-a-dict", "no-entry-conditions", "conditions-not-a-dict", "conditions-a-list"],
)
def test_predicate_both_with_unreadable_dsl_fails_closed(dsl: object) -> None:
    """G5: a both chromosome whose DSL cannot be read cannot be proven long-only."""
    assert _predicate_trades_short({"chromosome": {"direction": "both"}, "dsl": dsl}) is True
    assert _predicate_trades_short({"chromosome": {"direction": "both"}}) is True


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        ({"dsl": {"entry_conditions": {"short": ["rsi_short_entry_0 > 70"]}}}, True),
        (
            {
                "dsl": {
                    "entry_conditions": {
                        "long": ["rsi_entry_0 < 30"],
                        "short": ["rsi_short_entry_0 > 70"],
                    }
                }
            },
            True,
        ),
        ({"dsl": {"entry_conditions": _LEGACY_IDENTICAL_SIDES}}, False),
        ({"dsl": {"entry_conditions": {"long": ["rsi_entry_0 < 30"]}}}, False),
        ({}, False),
    ],
    ids=["short-only", "both-different", "both-identical", "long-only", "no-dsl"],
)
def test_predicate_without_chromosome_uses_entry_conditions(
    entry: dict[str, object], expected: bool
) -> None:
    """G6: no chromosome -> the dsl rule (identical sides stay long-only)."""
    assert _predicate_trades_short(entry) is expected


async def test_promote_blocks_1m_both_champion_with_its_own_short_side(
    client: tuple[AsyncClient, StateManager],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A both 1m champion that shorts is blocked without regime proof."""
    ac, state = client
    entry = _both_champion(_OWN_SHORT_SIDES, _cross_window(-1.2, -0.09, passed=False))
    run_id = _create_discovery_run_with_results(
        state,
        timeframe="1m",
        symbols=["BTCUSDT"],
        top_strategies=[entry],
        notes_extra=_CROSS_WINDOW_NOTES,
    )
    _patch_adverse_regime(monkeypatch)

    r = await ac.post(f"/api/discovery/results/{run_id}/promote/0")

    assert r.status_code == 409, r.text
    assert "opposing-regime cross-window validation" in r.json()["detail"]


async def test_promote_allows_1m_both_champion_with_opposing_regime_pass(
    client: tuple[AsyncClient, StateManager],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same both 1m champion promotes once a bull window passes."""
    ac, state = client
    entry = _both_champion(
        _OWN_SHORT_SIDES, _cross_window(0.9, 0.04, passed=True), name="ga_both_1m_pass"
    )
    run_id = _create_discovery_run_with_results(
        state,
        timeframe="1m",
        symbols=["BTCUSDT"],
        top_strategies=[entry],
        notes_extra=_CROSS_WINDOW_NOTES,
    )
    _patch_adverse_regime(monkeypatch)

    r = await ac.post(f"/api/discovery/results/{run_id}/promote/0")

    assert r.status_code == 201, r.text
    assert r.json()["name"] == "ga_both_1m_pass"


async def test_promote_allows_1m_legacy_both_with_identical_sides(
    client: tuple[AsyncClient, StateManager],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy identical-conditions both champions never shorted -> exempt.

    The cross-window on this entry FAILS the bar and the base regime is adverse,
    so a predicate that gated identical sides would answer 409.
    """
    ac, state = client
    entry = _both_champion(
        _LEGACY_IDENTICAL_SIDES,
        _cross_window(-1.2, -0.09, passed=False),
        name="ga_both_legacy_1m",
    )
    run_id = _create_discovery_run_with_results(
        state,
        timeframe="1m",
        symbols=["BTCUSDT"],
        top_strategies=[entry],
        notes_extra=_CROSS_WINDOW_NOTES,
    )
    _patch_adverse_regime(monkeypatch)

    r = await ac.post(f"/api/discovery/results/{run_id}/promote/0")

    assert r.status_code == 201, r.text
    assert r.json()["name"] == "ga_both_legacy_1m"


async def test_promote_blocks_1m_both_champion_with_unreadable_dsl(
    client: tuple[AsyncClient, StateManager],
) -> None:
    """A both 1m champion whose DSL we cannot read fails closed (409)."""
    ac, state = client
    entry: dict[str, object] = {
        "dsl": {"name": "ga_both_unreadable_1m", "entry_conditions": "junk"},
        "chromosome": {"direction": "both"},
        "score": 1.3,
        "trades": 12,
        "sharpe": 0.8,
    }
    run_id = _create_discovery_run_with_results(
        state,
        timeframe="1m",
        symbols=["BTCUSDT"],
        top_strategies=[entry],
    )

    r = await ac.post(f"/api/discovery/results/{run_id}/promote/0")

    assert r.status_code == 409, r.text
    assert "opposing-regime cross-window validation" in r.json()["detail"]


async def test_promote_blocks_1m_short_entry_without_chromosome(
    client: tuple[AsyncClient, StateManager],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No chromosome -> the entry-conditions rule still gates a 1m short."""
    ac, state = client
    entry: dict[str, object] = {
        "dsl": {
            "name": "ga_nodir_1m",
            "strategy_type": "momentum",
            "entry_conditions": {"short": ["rsi_short_entry_0 > 70"]},
            "exit_conditions": {"short": ["rsi_short_exit_0 < 40"]},
        },
        "score": 2.0,
        "trades": 44,
        "sharpe": 1.9,
        "cross_window": _cross_window(-1.2, -0.09, passed=False),
    }
    run_id = _create_discovery_run_with_results(
        state,
        timeframe="1m",
        symbols=["BTCUSDT"],
        top_strategies=[entry],
        notes_extra=_CROSS_WINDOW_NOTES,
    )
    _patch_adverse_regime(monkeypatch)

    r = await ac.post(f"/api/discovery/results/{run_id}/promote/0")

    assert r.status_code == 409, r.text
    assert "opposing-regime cross-window validation" in r.json()["detail"]


async def test_promote_allows_1m_short_entry_without_chromosome_once_proven(
    client: tuple[AsyncClient, StateManager],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same chromosome-less short entry promotes on a bull-window pass."""
    ac, state = client
    entry: dict[str, object] = {
        "dsl": {
            "name": "ga_nodir_1m_pass",
            "strategy_type": "momentum",
            "entry_conditions": {"short": ["rsi_short_entry_0 > 70"]},
            "exit_conditions": {"short": ["rsi_short_exit_0 < 40"]},
        },
        "score": 2.2,
        "trades": 46,
        "sharpe": 2.0,
        "cross_window": _cross_window(0.9, 0.04, passed=True),
    }
    run_id = _create_discovery_run_with_results(
        state,
        timeframe="1m",
        symbols=["BTCUSDT"],
        top_strategies=[entry],
        notes_extra=_CROSS_WINDOW_NOTES,
    )
    _patch_adverse_regime(monkeypatch)

    r = await ac.post(f"/api/discovery/results/{run_id}/promote/0")

    assert r.status_code == 201, r.text
    assert r.json()["name"] == "ga_nodir_1m_pass"


async def test_promote_allows_non_1m_both_champion_without_proof(
    client: tuple[AsyncClient, StateManager],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gate is 1m-only -- a 4h both champion promotes without proof."""
    ac, state = client
    entry = _both_champion(
        _OWN_SHORT_SIDES, _cross_window(-1.2, -0.09, passed=False), name="ga_both_4h"
    )
    run_id = _create_discovery_run_with_results(
        state,
        timeframe="4h",
        symbols=["BTCUSDT"],
        top_strategies=[entry],
        notes_extra=_CROSS_WINDOW_NOTES,
    )
    _patch_adverse_regime(monkeypatch)

    r = await ac.post(f"/api/discovery/results/{run_id}/promote/0")

    assert r.status_code == 201, r.text
    assert r.json()["name"] == "ga_both_4h"


# --- ADAPTIVE_RSI alpha floor (bead vibe-quant-b9uet): an old champion fails closed ---


def _old_arsi_champion(state: StateManager) -> int:
    dsl = _genome_dsl("genome_old_arsi", 30)
    dsl["indicators"] = {
        "rsi_entry_0": {"type": "RSI", "period": 14},
        "arsi_exit_0": {"type": "ADAPTIVE_RSI", "period": 14, "alpha": 0.3},
    }
    dsl["exit_conditions"] = {"long": ["arsi_exit_0 > 70"]}
    return _create_discovery_run_with_results(state, top_strategies=[{"dsl": dsl, "score": 0.9}])


def _row_counts(state: StateManager) -> tuple[int, int]:
    strategies = state.conn.execute("SELECT COUNT(*) FROM strategies").fetchone()[0]
    runs = state.conn.execute("SELECT COUNT(*) FROM backtest_runs").fetchone()[0]
    return strategies, runs


@pytest.mark.parametrize("action", ["promote", "replay"])
async def test_old_champion_below_alpha_floor_is_refused_without_rows(
    client: tuple[AsyncClient, StateManager], action: str
) -> None:
    ac, state = client
    run_id = _old_arsi_champion(state)
    before = _row_counts(state)

    r = await ac.post(f"/api/discovery/results/{run_id}/{action}/0")

    assert r.status_code == 422
    assert "ADAPTIVE_RSI alpha must be between 0.7 and 1.0 (got 0.3)" in r.text
    assert _row_counts(state) == before


# --- Timing-null recheck on promote (vibe-quant-clmmc.14 B15) ---

_NULL_POLICY = {"enforced": True, "draws": 500, "pct": 0.95, "exposure_max": 0.9, "base_seed": 7}


def _null_record(percentile: object, **extra: object) -> dict[str, object]:
    return {"percentile": percentile, "draws": 500, "exposure": 0.42, "fallback": None,
            "fallback_passed": None, **extra}  # fmt: skip


def _null_run(
    state: StateManager, record: object, *, policy: object = _NULL_POLICY, omit: bool = False
) -> int:
    """Three champions; index 2 carries ``record`` (absent with ``omit``), 0 and 1 pass."""
    third: dict[str, object] = {"dsl": _genome_dsl("genome_tn3", 20), "score": 0.8}
    if not omit:
        third["timing_null"] = record
    top = [
        {"dsl": _genome_dsl("genome_tn1", 40), "score": 1.5, "timing_null": _null_record(0.99)},
        {"dsl": _genome_dsl("genome_tn2", 30), "score": 1.1, "timing_null": _null_record(0.97)},
        third,
    ]
    extra = {} if policy is None else {"timing_null_gate": policy}
    return _create_discovery_run_with_results(
        state, symbols=["BTCUSDT"], top_strategies=top, notes_extra=extra
    )


_FALLBACK = "Buy-and-hold: return 0.0100 <= buy-and-hold 0.3000"
_UNTESTABLE = "Timing null: exposure 0.9401 > 0.90, timing untestable (not certified)"


@pytest.mark.parametrize(
    ("record", "policy", "omit"),
    [
        (None, None, True),
        (_null_record(0.5), {**_NULL_POLICY, "enforced": False}, False),
        (_null_record(0.96), _NULL_POLICY, False),
        (_null_record(0.95), _NULL_POLICY, False),
    ],
    ids=["policy-absent", "not-enforced", "pct-0.96", "pct-0.95-edge"],
)  # fmt: skip
async def test_promote_passes_the_timing_null_recheck(
    client: tuple[AsyncClient, StateManager], record: object, policy: object, omit: bool
) -> None:
    ac, state = client
    run_id = _null_run(state, record, policy=policy, omit=omit)
    popen, alive = _popen_patches()
    with popen as mock_popen, alive:
        mock_popen.return_value.pid = 4242
        r = await ac.post(f"/api/discovery/results/{run_id}/promote/2")
    assert r.status_code == 201, r.text
    assert r.json()["name"] == "genome_tn3"


@pytest.mark.parametrize(
    ("record", "omit", "detail"),
    [
        (_null_record(0.94), False, "Timing null: percentile 0.9400 < 0.95"),
        (_null_record(0.9499), False, "Timing null: percentile 0.9499 < 0.95"),
        (None, True, "Timing null: record unreadable (missing)"),
        (None, False, "Timing null: record unreadable (missing)"),
        ("x", False, "Timing null: record unreadable (str)"),
        (_null_record(float("nan")), False, "Timing null: record unreadable (percentile nan)"),
        (_null_record(1.2), False, "Timing null: record unreadable (percentile 1.2)"),
        (_null_record(10**400), False,
         "Timing null: record unreadable (percentile beyond float range)"),
        (_null_record(float("inf")), False, "Timing null: record unreadable (percentile inf)"),
        (_null_record("inf"), False, "Timing null: record unreadable (percentile 'inf')"),
        (_null_record(None, exposure=0.9401, fallback=_FALLBACK, fallback_passed=False), False,
         _UNTESTABLE),
        (_null_record(None, exposure=0.9401, fallback="passed", fallback_passed=True), False,
         _UNTESTABLE),
    ],
    ids=["pct-0.94", "pct-0.9499", "record-missing", "record-null", "record-str", "pct-nan",
         "pct-1.2", "pct-int-overflow", "pct-inf", "pct-inf-str", "fallback-failed",
         "legacy-fallback-passed"],
)  # fmt: skip
@pytest.mark.parametrize("mode", ["screening", "validation"])
async def test_promote_refuses_a_failed_timing_null_with_no_row(
    client: tuple[AsyncClient, StateManager], record: object, omit: bool, detail: str, mode: str
) -> None:
    """B15 / GATES-8: the selected champion's record, judged by the run's own policy with the
    gate's rule, refuses before any strategies or backtest_runs row exists."""
    ac, state = client
    run_id = _null_run(state, record, omit=omit)
    before = _table_counts(state)
    popen, alive = _popen_patches()
    with popen as mock_popen, alive:
        mock_popen.return_value.pid = 4242
        r = await ac.post(f"/api/discovery/results/{run_id}/promote/2?mode={mode}")
        assert r.status_code == 409, r.text
        assert r.json()["detail"] == detail
        assert _table_counts(state) == before
        ok = await ac.post(f"/api/discovery/results/{run_id}/promote/0?mode={mode}")
    assert ok.status_code == 201, ok.text  # same run, champion 0 passes its own record


async def test_promote_refuses_an_unreadable_timing_null_policy(
    client: tuple[AsyncClient, StateManager],
) -> None:
    ac, state = client
    run_id = _null_run(state, _null_record(0.99), policy={**_NULL_POLICY, "enforced": "yes"})
    before = _table_counts(state)
    r = await ac.post(f"/api/discovery/results/{run_id}/promote/2")
    assert r.status_code == 409, r.text
    assert r.json()["detail"] == (
        "Timing null: policy unreadable (timing_null_gate.enforced not a bool: 'yes')"
    )
    assert _table_counts(state) == before


@pytest.mark.parametrize(
    ("policy", "shown"),
    [
        (None, None),
        ({**_NULL_POLICY, "pct": 0.9}, {**_NULL_POLICY, "pct": 0.9}),
        ("x", {"unreadable": "timing_null_gate is not an object: 'x'"}),
        ({**_NULL_POLICY, "pct": 2}, {"unreadable": "timing_null_gate.pct out of (0, 1]: 2"}),
    ],
    ids=["off", "on", "non-dict", "bad-pct"],
)
async def test_results_carry_the_run_timing_null_policy(
    client: tuple[AsyncClient, StateManager], policy: object, shown: object
) -> None:
    """The results page reads the run's own pct / exposure_max (never a UI constant); a
    policy promote would refuse as unreadable comes back as an ``unreadable`` marker."""
    ac, state = client
    run_id = _null_run(state, _null_record(0.96), policy=policy)
    r = await ac.get(f"/api/discovery/results/{run_id}")
    assert r.status_code == 200, r.text
    assert r.json()["timing_null_gate"] == shown
