from __future__ import annotations

from typing import TYPE_CHECKING

from vibe_quant.db.state_manager import StateManager
from vibe_quant.discovery.fitness import FitnessResult
from vibe_quant.discovery.operators import (
    ConditionType,
    Direction,
    StrategyChromosome,
    StrategyGene,
)
from vibe_quant.discovery.pipeline import HoldoutResult

if TYPE_CHECKING:
    from pathlib import Path


def create_discovery_run(db_path: Path, *, parameters: dict[str, object] | None = None) -> int:
    state = StateManager(db_path)
    run_id = state.create_backtest_run(
        strategy_id=None,
        run_mode="discovery",
        symbols=["BTCUSDT"],
        timeframe="1h",
        start_date="2024-01-01",
        end_date="2025-01-01",
        parameters=parameters or {},
    )
    state.close()
    return run_id


def run_count(state: StateManager, table: str = "backtest_runs") -> int:
    return int(state.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


def champion_chromosome() -> StrategyChromosome:
    return StrategyChromosome(
        entry_genes=[StrategyGene("RSI", {"period": 14.0}, ConditionType.LT, 30.0)],
        exit_genes=[StrategyGene("RSI", {"period": 14.0}, ConditionType.GT, 70.0)],
        stop_loss_pct=2.0,
        take_profit_pct=4.0,
        direction=Direction.SHORT,
    )


def champion_fitness(**overrides: object) -> FitnessResult:
    base: dict[str, object] = {
        "sharpe_ratio": 1.5,
        "max_drawdown": 0.05,
        "profit_factor": 1.8,
        "total_trades": 100,
        "total_return": 0.10,
        "complexity_penalty": 0.0,
        "overtrade_penalty": 0.0,
        "sl_tp_penalty": 0.0,
        "raw_score": 1.0,
        "adjusted_score": 1.0,
        "passed_filters": True,
        "filter_results": {},
        **overrides,
    }
    return FitnessResult(**base)


def champion_holdout() -> HoldoutResult:
    return HoldoutResult(
        sharpe_ratio=0.8,
        max_drawdown=0.03,
        profit_factor=1.2,
        total_trades=30,
        total_return=0.02,
    )
