"""WebSocket endpoint for paper trading position/PnL updates."""

from __future__ import annotations

from fastapi import APIRouter, WebSocket

from vibe_quant.api.ws.manager import serve

router = APIRouter()


@router.websocket("/ws/trading")
async def ws_trading(websocket: WebSocket) -> None:
    await serve(websocket, "trading")
