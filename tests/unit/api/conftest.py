"""Shared fixtures for the API test modules."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from tests.unit.conftest import open_api
from vibe_quant.api import mark_precheck
from vibe_quant.api.app import create_app
from vibe_quant.api.ws.manager import ConnectionManager
from vibe_quant.data.catalog import CatalogManager
from vibe_quant.db.state_manager import StateManager
from vibe_quant.jobs.manager import BacktestJobManager

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from pathlib import Path


@pytest.fixture()
def tmp_db(tmp_path: Path) -> Path:
    return tmp_path / "test.db"


@pytest.fixture()
async def integration_client(tmp_db: Path) -> AsyncIterator[AsyncClient]:
    """Create app with temp DB, manually wire up lifespan deps."""
    app = create_app()

    state_mgr = StateManager(db_path=tmp_db)
    # Force schema init
    _ = state_mgr.conn

    job_mgr = BacktestJobManager(tmp_db)  # never the real default DB
    catalog_mgr = CatalogManager()
    ws_mgr = ConnectionManager()
    await ws_mgr.start()

    app.state.state_manager = state_mgr
    app.state.job_manager = job_mgr
    app.state.catalog_manager = catalog_mgr
    app.state.ws_manager = ws_mgr

    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac

    await ws_mgr.stop()
    job_mgr.close()
    state_mgr.close()


@pytest.fixture()
def mark_precheck_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[object, ...]]:
    """Record the MARK-coverage precheck calls of a launch instead of opening the real catalog.

    The recorded args are ``(catalog_path, symbols, start_ns, end_ns)``.
    """
    calls: list[tuple[object, ...]] = []

    def _record(*args: object) -> None:
        calls.append(args)

    monkeypatch.setattr(mark_precheck, "check_mark_coverage", _record)
    return calls


@pytest.fixture()
async def api_client(
    tmp_db: Path,
) -> AsyncIterator[tuple[AsyncClient, StateManager, BacktestJobManager]]:
    async with open_api(tmp_db) as api:
        yield api.ac, api.state, api.jobs


@pytest.fixture()
def client(api_client: tuple[AsyncClient, StateManager, BacktestJobManager]):
    return api_client


@pytest.fixture()
def research_client(sm: StateManager) -> Iterator[TestClient]:
    """Sync TestClient for the research router tests, overriding ``get_state_manager``."""
    from vibe_quant.api.deps import get_state_manager

    app = create_app()
    app.dependency_overrides[get_state_manager] = lambda: sm
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def _isolate_log_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Redirect on-disk extraction logs into tmp so router tests don't leak
    writes into the repo's data/research/logs/ tree."""
    from vibe_quant.research import extraction_log

    root = tmp_path / "research-logs"
    monkeypatch.setattr(extraction_log, "DEFAULT_LOG_ROOT", root)
    yield root


@pytest.fixture()
def _isolate_reddit_registry() -> Iterator[None]:
    """Reset the research source registry around a test and register a stub reddit source."""
    from vibe_quant.research.sources import _reset_for_tests, register_source

    _reset_for_tests()

    @register_source("reddit")
    class FakeReddit:
        name = "reddit"

        def fetch(self, since, limit):  # noqa: ARG002
            yield from ()

    yield
    _reset_for_tests()
