"""Tests for SQLite state database."""

from pathlib import Path

import pytest

from vibe_quant.db import StateManager, get_connection


class TestConnection:
    """Tests for database connection factory."""

    def test_connection_enables_wal_mode(self, tmp_path: Path) -> None:
        """Connection should enable WAL journal mode."""
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)
        cursor = conn.execute("PRAGMA journal_mode;")
        mode = cursor.fetchone()[0]
        assert mode == "wal"
        conn.close()

    def test_connection_enables_foreign_keys(self, tmp_path: Path) -> None:
        """Connection should enable foreign keys."""
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)
        cursor = conn.execute("PRAGMA foreign_keys;")
        enabled = cursor.fetchone()[0]
        assert enabled == 1
        conn.close()


class TestStateManager:
    """Tests for StateManager CRUD operations."""

    @pytest.fixture
    def state_manager(self, tmp_path: Path) -> StateManager:
        """Create StateManager with temp database."""
        db_path = tmp_path / "test.db"
        manager = StateManager(db_path)
        yield manager
        manager.close()

    def test_create_and_get_strategy(self, state_manager: StateManager) -> None:
        """Should create and retrieve a strategy."""
        dsl_config = {
            "name": "test_strategy",
            "timeframe": "5m",
            "indicators": {"rsi": {"type": "RSI", "period": 14}},
        }
        strategy_id = state_manager.create_strategy(
            name="test_strategy",
            dsl_config=dsl_config,
            description="Test description",
            strategy_type="technical",
        )
        assert strategy_id > 0

        strategy = state_manager.get_strategy(strategy_id)
        assert strategy is not None
        assert strategy["name"] == "test_strategy"
        assert strategy["dsl_config"] == dsl_config
        assert strategy["description"] == "Test description"
        assert strategy["strategy_type"] == "technical"
        assert strategy["version"] == 1
        assert strategy["is_active"] == 1

    def test_list_strategies(self, state_manager: StateManager) -> None:
        """Should list all active strategies."""
        state_manager.create_strategy(name="strategy1", dsl_config={})
        state_manager.create_strategy(name="strategy2", dsl_config={})

        strategies = state_manager.list_strategies()
        assert len(strategies) == 2

    def test_update_strategy(self, state_manager: StateManager) -> None:
        """Should update strategy and increment version."""
        strategy_id = state_manager.create_strategy(name="update_test", dsl_config={})

        new_config = {"updated": True}
        state_manager.update_strategy(strategy_id, dsl_config=new_config)

        strategy = state_manager.get_strategy(strategy_id)
        assert strategy is not None
        assert strategy["dsl_config"] == new_config
        assert strategy["version"] == 2

    def test_create_and_get_sizing_config(self, state_manager: StateManager) -> None:
        """Should create and retrieve sizing config."""
        config_id = state_manager.create_sizing_config(
            name="default_sizing",
            method="fixed_fractional",
            config={"risk_per_trade": 0.02, "max_position_pct": 0.10},
        )
        assert config_id > 0

        config = state_manager.get_sizing_config(config_id)
        assert config is not None
        assert config["method"] == "fixed_fractional"
        assert config["config"]["risk_per_trade"] == 0.02

    def test_create_and_get_risk_config(self, state_manager: StateManager) -> None:
        """Should create and retrieve risk config."""
        config_id = state_manager.create_risk_config(
            name="default_risk",
            strategy_level={"max_drawdown_halt_pct": 0.15},
            portfolio_level={"max_portfolio_drawdown_pct": 0.20},
        )
        assert config_id > 0

        config = state_manager.get_risk_config(config_id)
        assert config is not None
        assert config["strategy_level"]["max_drawdown_halt_pct"] == 0.15
        assert config["portfolio_level"]["max_portfolio_drawdown_pct"] == 0.20

    def test_create_and_get_backtest_run(self, state_manager: StateManager) -> None:
        """Should create and retrieve backtest run."""
        strategy_id = state_manager.create_strategy(name="bt_strategy", dsl_config={})

        run_id = state_manager.create_backtest_run(
            strategy_id=strategy_id,
            run_mode="screening",
            symbols=["BTCUSDT-PERP", "ETHUSDT-PERP"],
            timeframe="5m",
            start_date="2024-01-01",
            end_date="2024-12-31",
            parameters={"rsi_period": 14},
            latency_preset="retail",
        )
        assert run_id > 0

        run = state_manager.get_backtest_run(run_id)
        assert run is not None
        assert run["run_mode"] == "screening"
        assert run["symbols"] == ["BTCUSDT-PERP", "ETHUSDT-PERP"]
        assert run["parameters"]["rsi_period"] == 14
        assert run["status"] == "pending"

    def test_mark_pareto_optimal(self, state_manager: StateManager) -> None:
        """Should mark sweep results as Pareto optimal."""
        strategy_id = state_manager.create_strategy(name="pareto_test", dsl_config={})
        run_id = state_manager.create_backtest_run(
            strategy_id=strategy_id,
            run_mode="screening",
            symbols=["BTCUSDT-PERP"],
            timeframe="5m",
            start_date="2024-01-01",
            end_date="2024-12-31",
            parameters={},
        )

        result_id = state_manager.save_sweep_result(
            run_id, {"parameters": {"rsi": 14}, "sharpe_ratio": 1.5}
        )
        state_manager.mark_pareto_optimal([result_id])

        pareto = state_manager.get_sweep_results(run_id, pareto_only=True)
        assert len(pareto) == 1
        assert pareto[0]["is_pareto_optimal"] == 1
