"""/api/paper/start refuses a cap above the run's leverage (D-S5, task P1).

Contract rows P9 (422 before any credentials check or run row) and P10 (a default
launch is unchanged). The endpoint calls the one shared rule
:func:`vibe_quant.paper.config.check_paper_exposure` after the validation-run and
symbol checks and before ``_require_credentials`` / ``create_backtest_run``, so a
refusal costs no run row and no job.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests.unit.api.test_paper_trading import DSL


class Ctx:
    def __init__(self, rig: Any) -> None:
        self.ac = rig.ac
        self.state = rig.state
        self.jobs = rig.jobs
        self.tmp = rig.tmp
        self.launched: list[list[str]] = rig.launched
        self.strategy_id = self.state.create_strategy("test_strategy", DSL)
        self.leverage_2 = self._run({"leverage": 2})
        self.default_run = self._run({})

    def _run(self, parameters: dict[str, Any]) -> int:
        rid = self.state.create_backtest_run(
            strategy_id=self.strategy_id,
            run_mode="validation",
            symbols=["BTCUSDT"],
            timeframe="1h",
            start_date="2024-01-01",
            end_date="2024-12-31",
            parameters=dict(parameters),
        )
        self.state.update_backtest_run_status(rid, "completed")
        return rid

    def run_count(self) -> int:
        row = self.state.conn.execute("SELECT COUNT(*) FROM backtest_runs").fetchone()
        return int(row[0])


@pytest.fixture()
def ctx(paper_api_rig: Any) -> Ctx:
    return Ctx(paper_api_rig)


async def test_start_422_before_row_and_credentials(
    ctx: Ctx, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P9: with NO credentials set the refusal is still 422 (checked first); no row, no job."""
    monkeypatch.delenv("BINANCE_TESTNET_API_KEY")
    monkeypatch.delenv("BINANCE_TESTNET_API_SECRET")
    before = ctx.run_count()

    r = await ctx.ac.post(
        "/api/paper/start",
        json={"validation_run_id": ctx.leverage_2, "max_position_pct": 3.0},
    )

    assert r.status_code == 422, r.text
    assert r.json()["detail"] == (
        "paper refuses to start: max_position_pct (3.0) must not exceed leverage (2.0) "
        f"(max_position_pct from paper sizing override; leverage from validation run "
        f"{ctx.leverage_2})"
    )
    assert ctx.run_count() == before, "the refusal must not create a backtest run row"
    assert ctx.launched == [], "the refusal must not start a job"


def _launched_config(ctx: Ctx) -> dict[str, Any]:
    import json
    from pathlib import Path

    command = ctx.launched[-1]
    path = next(Path(part) for part in command if part.endswith(".json"))
    data: dict[str, Any] = json.loads(path.read_text())
    return data


async def test_start_forwards_max_margin_pct_as_a_number(ctx: Ctx) -> None:
    """The cushion override reaches the node's config file as a JSON number; absent stays absent."""
    r = await ctx.ac.post(
        "/api/paper/start", json={"validation_run_id": ctx.default_run, "max_margin_pct": 0.3}
    )
    assert r.status_code == 201, r.text
    assert _launched_config(ctx)["sizing"]["max_margin_pct"] == 0.3

    r = await ctx.ac.post("/api/paper/start", json={"validation_run_id": ctx.default_run})
    assert r.status_code == 201, r.text
    assert "max_margin_pct" not in _launched_config(ctx).get("sizing", {})


@pytest.mark.parametrize("bad", [0, -0.1, 1.01, True])
async def test_start_rejects_bad_max_margin_pct(ctx: Ctx, bad: object) -> None:
    before = ctx.run_count()
    r = await ctx.ac.post(
        "/api/paper/start", json={"validation_run_id": ctx.default_run, "max_margin_pct": bad}
    )
    assert r.status_code == 422, r.text
    assert ctx.run_count() == before and ctx.launched == []


async def test_start_accepts_max_margin_pct_of_exactly_one(ctx: Ctx) -> None:
    r = await ctx.ac.post(
        "/api/paper/start", json={"validation_run_id": ctx.default_run, "max_margin_pct": 1}
    )
    assert r.status_code == 201, r.text
