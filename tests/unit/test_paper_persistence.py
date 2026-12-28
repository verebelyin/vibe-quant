from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING

import pytest

from vibe_quant.paper import lineage
from vibe_quant.paper.persistence import StateCheckpoint, StatePersistence

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path


async def _wait_until(predicate: Callable[[], bool], timeout: float = 5.0) -> bool:
    """Yield to the loop until ``predicate`` is true (bounded, no wall-clock sleep)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.005)
    return predicate()


class TestStatePersistence:
    @pytest.fixture
    def persistence(self, tmp_path: Path) -> Generator[StatePersistence]:
        db_path = tmp_path / "test_persistence.db"
        p = StatePersistence(db_path, trader_id="PAPER-TEST", checkpoint_interval=1)
        yield p
        p.close()

    def test_save_and_load_checkpoint(self, persistence: StatePersistence) -> None:
        checkpoint = StateCheckpoint(
            trader_id="PAPER-TEST",
            positions={"btc": {"quantity": 0.5, "entry_price": 42000.0}},
            orders={"order1": {"side": "SELL", "price": 45000.0}},
            balance={"total": 10000.0, "available": 8000.0, "margin": 2000.0},
            node_status={"state": "running", "daily_pnl": 150.0},
        )
        checkpoint_id = persistence.save_checkpoint(checkpoint)
        assert checkpoint_id > 0

        loaded = persistence.load_latest_checkpoint()
        assert loaded is not None
        assert loaded.trader_id == "PAPER-TEST"
        assert loaded.positions["btc"]["quantity"] == 0.5
        assert loaded.orders["order1"]["side"] == "SELL"
        assert loaded.balance["total"] == 10000.0
        assert loaded.node_status["daily_pnl"] == 150.0

    def test_load_latest_filters_by_trader(self, persistence: StatePersistence) -> None:
        persistence.save_checkpoint(
            StateCheckpoint(trader_id="PAPER-TEST", balance={"total": 1000.0})
        )
        persistence.save_checkpoint(
            StateCheckpoint(trader_id="OTHER-TRADER", balance={"total": 9999.0})
        )
        persistence.save_checkpoint(
            StateCheckpoint(trader_id="PAPER-TEST", balance={"total": 2000.0})
        )

        latest = persistence.load_latest_checkpoint("PAPER-TEST")
        assert latest is not None
        assert latest.balance["total"] == 2000.0

        other = persistence.load_latest_checkpoint("OTHER-TRADER")
        assert other is not None
        assert other.balance["total"] == 9999.0

    def test_list_checkpoints(self, persistence: StatePersistence) -> None:
        for i in range(5):
            persistence.save_checkpoint(StateCheckpoint(trader_id="PAPER-TEST", balance={"seq": i}))

        checkpoints = persistence.list_checkpoints(limit=3)
        assert len(checkpoints) == 3
        # Most recent first
        assert checkpoints[0].balance["seq"] == 4
        assert checkpoints[1].balance["seq"] == 3
        assert checkpoints[2].balance["seq"] == 2

    def test_delete_old_checkpoints(self, persistence: StatePersistence) -> None:
        for i in range(10):
            persistence.save_checkpoint(StateCheckpoint(trader_id="PAPER-TEST", balance={"seq": i}))

        deleted = persistence.delete_old_checkpoints(keep_count=3)
        assert deleted == 7

        remaining = persistence.list_checkpoints(limit=100)
        assert len(remaining) == 3
        # Should keep most recent
        assert remaining[0].balance["seq"] == 9
        assert remaining[1].balance["seq"] == 8
        assert remaining[2].balance["seq"] == 7


class TestHasAccountCheckpoint:
    """Does this account have ANY saved risk state (any trader)?"""

    @pytest.fixture
    def store(self, tmp_path: Path) -> Generator[StatePersistence]:
        p = StatePersistence(tmp_path / "accounts.db", trader_id="OWN-001")
        yield p
        p.close()

    @staticmethod
    def _save(store: StatePersistence, trader_id: str, node_status: dict[str, object]) -> None:
        store.save_checkpoint(StateCheckpoint(trader_id=trader_id, node_status=node_status))

    @staticmethod
    def _save_raw(store: StatePersistence, trader_id: str, node_status: str) -> None:
        store.conn.execute(
            """INSERT INTO paper_trading_checkpoints
               (trader_id, positions, orders, balance, node_status)
               VALUES (?, '{}', '{}', '{}', ?)""",
            (trader_id, node_status),
        )
        store.conn.commit()

    def test_legacy_row_of_another_trader_does_not_count(self, store: StatePersistence) -> None:
        self._save(store, "OTHER-001", {"state": "running"})
        assert lineage.has_prior_state(store, "binance:live:aaaa", "OWN-001") is False

    def test_invalid_json_of_another_trader_does_not_count(self, store: StatePersistence) -> None:
        self._save_raw(store, "OTHER-001", "{not json")
        assert lineage.has_prior_state(store, "binance:live:aaaa", "OWN-001") is False


class TestLatestEnvCheckpoint:
    @pytest.fixture
    def store(self, tmp_path: Path) -> Generator[StatePersistence]:
        p = StatePersistence(tmp_path / "env.db", trader_id="OWN-001")
        yield p
        p.close()

    _save = staticmethod(TestHasAccountCheckpoint._save)
    _save_raw = staticmethod(TestHasAccountCheckpoint._save_raw)

    def test_same_env_and_legacy_rows_count(self, store: StatePersistence) -> None:
        self._save(store, "OWN-001", {"account": "binance:live:aaaa"})
        self._save(store, "OWN-001", {"account": "binance:testnet:aaaa"})
        self._save(store, "OWN-001", {"account": "binance:live:bbbb"})
        latest = lineage.latest_in_env(store, "OWN-001", "binance:live:aaaa")
        assert latest is not None
        assert latest.node_status == {"account": "binance:live:bbbb"}
        # a JSON null account is this env, and being newest it wins
        self._save(store, "OWN-001", {"account": None})
        latest = lineage.latest_in_env(store, "OWN-001", "binance:live:aaaa")
        assert latest is not None
        assert latest.node_status == {"account": None}
        # so is a legacy row without the key
        self._save(store, "OWN-001", {"state": "running"})
        latest = lineage.latest_in_env(store, "OWN-001", "binance:live:aaaa")
        assert latest is not None
        assert latest.node_status == {"state": "running"}

    def test_other_env_rows_skipped(self, store: StatePersistence) -> None:
        self._save(store, "OWN-001", {"account": "binance:testnet:aaaa"})
        assert lineage.latest_in_env(store, "OWN-001", "binance:live:aaaa") is None
        latest = lineage.latest_in_env(store, "OWN-001", "binance:testnet:aaaa")
        assert latest is not None
        assert latest.node_status == {"account": "binance:testnet:aaaa"}
        self._save(store, "OWN-001", {"account": "other:live:aaaa"})
        assert lineage.latest_in_env(store, "OWN-001", "binance:live:aaaa") is None

    def test_env_prefix_without_hash_is_skipped(self, store: StatePersistence) -> None:
        self._save_raw(store, "OWN-001", '{"account": "binance:live"}')
        assert lineage.latest_in_env(store, "OWN-001", "binance:live:aaaa") is None
        self._save(store, "OWN-001", {"account": "binance:livex:aaaa"})
        assert lineage.latest_in_env(store, "OWN-001", "binance:live:aaaa") is None
        self._save(store, "OWN-001", {"account": "binance:live:aaaa"})
        latest = lineage.latest_in_env(store, "OWN-001", "binance:live:aaaa")
        assert latest is not None
        assert latest.node_status == {"account": "binance:live:aaaa"}


class TestPeriodicCheckpointing:
    @pytest.fixture
    def persistence(self, tmp_path: Path) -> Generator[StatePersistence]:
        db_path = tmp_path / "periodic_test.db"
        p = StatePersistence(db_path, trader_id="PAPER-PERIODIC", checkpoint_interval=0.02)
        yield p
        p.close()

    @pytest.mark.asyncio
    async def test_periodic_checkpoint_creates_records(self, persistence: StatePersistence) -> None:
        counter = 0

        def get_state() -> StateCheckpoint:
            nonlocal counter
            counter += 1
            return StateCheckpoint(
                trader_id="PAPER-PERIODIC",
                balance={"checkpoint_num": counter},
            )

        await persistence.start_periodic_checkpointing(get_state)
        try:
            assert await _wait_until(lambda: len(persistence.list_checkpoints()) >= 2)
        finally:
            await persistence.stop_periodic_checkpointing()

        checkpoints = persistence.list_checkpoints()
        assert len(checkpoints) >= 2

    @pytest.mark.asyncio
    async def test_stop_periodic_checkpointing(self, persistence: StatePersistence) -> None:
        call_count = 0

        def get_state() -> StateCheckpoint:
            nonlocal call_count
            call_count += 1
            return StateCheckpoint(trader_id="PAPER-PERIODIC")

        await persistence.start_periodic_checkpointing(get_state)
        assert await _wait_until(lambda: call_count >= 2)

        count_at_stop = call_count
        await persistence.stop_periodic_checkpointing()

        # Several more intervals' worth of time must pass with no callbacks.
        await asyncio.sleep(0.3)
        assert call_count == count_at_stop
