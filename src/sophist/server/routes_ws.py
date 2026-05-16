"""WebSocket route streaming live events to the browser."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, is_dataclass
from uuid import UUID

import structlog
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from ..context import Context

logger = structlog.get_logger(__name__)


def build_ws_router(ctx: Context) -> APIRouter:
    router = APIRouter()

    @router.websocket("/ws/events")
    async def events(ws: WebSocket) -> None:
        await ws.accept()
        logger.info("ws.client_connected")
        try:
            async for event in ctx.bus.subscribe(topics=None):
                payload = {"topic": event.topic, "data": _serialize(event.payload)}
                await ws.send_json(payload)
        except WebSocketDisconnect:
            logger.info("ws.client_disconnected")
        except asyncio.CancelledError:
            raise
        except Exception as e:
            logger.error("ws.error", error=str(e))
            try:
                await ws.close()
            except Exception:
                pass

    return router


def _serialize(obj: object) -> object:
    """Make payloads JSON-safe (handle UUIDs, datetimes, dataclasses).

    Note: do NOT use `hasattr(obj, "hex")` to detect UUIDs — Python's `float`
    also has a `.hex()` method, so the duck-typed check would silently
    stringify every float in the payload (duration_s, similarity scores,
    stage latencies), breaking client code that does `.toFixed()` etc.
    """
    if is_dataclass(obj) and not isinstance(obj, type):
        return _serialize(asdict(obj))
    if isinstance(obj, dict):
        return {str(k): _serialize(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_serialize(v) for v in obj]
    if isinstance(obj, UUID):
        return str(obj)
    if hasattr(obj, "isoformat"):
        return obj.isoformat()  # datetime
    return obj
