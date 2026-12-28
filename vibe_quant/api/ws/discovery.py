"""WebSocket endpoint for discovery generation progress."""

from __future__ import annotations

from fastapi import APIRouter, WebSocket

from vibe_quant.api.ws.manager import serve

router = APIRouter()


@router.websocket("/ws/discovery")
async def ws_discovery(websocket: WebSocket) -> None:
    await serve(websocket, "discovery")
