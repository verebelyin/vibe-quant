from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from httpx import AsyncClient


@pytest.fixture()
def client(integration_client: AsyncClient) -> AsyncClient:
    return integration_client


async def test_health(client: AsyncClient) -> None:
    r = await client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


_STRATEGY_BODY = {
    "name": "test_sma_cross",
    "dsl_config": {"entry": "sma_cross", "exit": "trailing_stop"},
    "description": "test strategy",
    "strategy_type": "technical",
}


async def test_create_strategy(client: AsyncClient) -> None:
    r = await client.post("/api/strategies", json=_STRATEGY_BODY)
    assert r.status_code == 201
    data = r.json()
    assert data["name"] == "test_sma_cross"
    assert data["id"] >= 1


async def test_list_strategies(client: AsyncClient) -> None:
    await client.post("/api/strategies", json=_STRATEGY_BODY)
    r = await client.get("/api/strategies")
    assert r.status_code == 200
    data = r.json()
    assert "strategies" in data
    assert len(data["strategies"]) >= 1


async def test_get_strategy_not_found(client: AsyncClient) -> None:
    r = await client.get("/api/strategies/999999")
    assert r.status_code == 404


async def test_update_strategy(client: AsyncClient) -> None:
    cr = await client.post("/api/strategies", json=_STRATEGY_BODY)
    sid = cr.json()["id"]
    r = await client.put(
        f"/api/strategies/{sid}",
        json={"description": "updated desc"},
    )
    assert r.status_code == 200
    assert r.json()["description"] == "updated desc"


async def test_delete_strategy(client: AsyncClient) -> None:
    cr = await client.post("/api/strategies", json=_STRATEGY_BODY)
    sid = cr.json()["id"]
    r = await client.delete(f"/api/strategies/{sid}")
    assert r.status_code == 204


_SIZING_BODY = {
    "name": "test_sizing",
    "method": "fixed_fraction",
    "config": {"fraction": 0.02},
}

_RISK_BODY = {
    "name": "test_risk",
    "strategy_level": {"max_drawdown": 0.15},
    "portfolio_level": {"max_correlation": 0.7},
}


async def test_list_sizing_configs(client: AsyncClient) -> None:
    r = await client.get("/api/settings/sizing")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


async def test_create_sizing_config(client: AsyncClient) -> None:
    r = await client.post("/api/settings/sizing", json=_SIZING_BODY)
    assert r.status_code == 201
    data = r.json()
    assert data["name"] == "test_sizing"
    assert data["id"] >= 1


async def test_list_risk_configs(client: AsyncClient) -> None:
    r = await client.get("/api/settings/risk")
    assert r.status_code == 200
    assert isinstance(r.json(), list)


async def test_create_risk_config(client: AsyncClient) -> None:
    r = await client.post("/api/settings/risk", json=_RISK_BODY)
    assert r.status_code == 201
    data = r.json()
    assert data["name"] == "test_risk"
    assert data["id"] >= 1


async def test_latency_presets(client: AsyncClient) -> None:
    r = await client.get("/api/settings/latency-presets")
    assert r.status_code == 200
    presets = r.json()
    assert len(presets) == 6
    names = {p["name"] for p in presets}
    assert "co_located" in names
    assert "near_exchange" in names
    assert "retail" in names
    assert "cloud" in names


async def test_indicator_pool(client: AsyncClient) -> None:
    r = await client.get("/api/discovery/indicator-pool")
    assert r.status_code == 200
    pool = r.json()
    assert isinstance(pool, list)
    assert len(pool) > 0
    assert "name" in pool[0]
