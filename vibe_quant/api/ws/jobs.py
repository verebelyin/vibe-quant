"""WebSocket endpoint for job status updates."""

from __future__ import annotations

from fastapi import APIRouter, WebSocket

from vibe_quant.api.ws.manager import serve

router = APIRouter()


@router.websocket("/ws/jobs")
async def ws_jobs(websocket: WebSocket) -> None:
    await serve(websocket, "jobs")
