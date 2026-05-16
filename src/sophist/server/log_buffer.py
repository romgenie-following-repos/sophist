"""Ring buffer + structlog processor that captures log entries for the dev console.

The buffer holds the most recent N rendered log lines as dicts. The structlog
processor inserts entries into the buffer and publishes them on the event bus
so live subscribers (the dev console WebSocket) see them immediately.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Iterable
from typing import Any

# Topic for log entries on the event bus.
LOG_TOPIC = "log.entry"


class LogRingBuffer:
    """Bounded buffer of recent log entries. Last N entries are kept."""

    def __init__(self, maxlen: int = 2000) -> None:
        self._buffer: deque[dict[str, Any]] = deque(maxlen=maxlen)

    def append(self, entry: dict[str, Any]) -> None:
        self._buffer.append(entry)

    def snapshot(self, limit: int | None = None) -> list[dict[str, Any]]:
        """Return a list copy of the buffer (oldest first)."""
        items = list(self._buffer)
        if limit is not None and limit > 0:
            items = items[-limit:]
        return items

    def __iter__(self) -> Iterable[dict[str, Any]]:
        return iter(list(self._buffer))


def build_log_processor(
    buffer: LogRingBuffer,
    bus_publish: Any | None = None,
) -> Any:
    """A structlog processor that captures every log event.

    The processor is invoked synchronously inside structlog; it can't await,
    so when bus_publish is supplied it schedules the publish on the running
    event loop via asyncio.get_event_loop().call_soon_threadsafe so the
    structlog log call itself stays non-blocking.

    Returns the processor function.
    """
    import asyncio

    def processor(logger, method_name, event_dict):  # noqa: ANN001
        # event_dict is the structured payload structlog has built so far.
        # We snapshot the fields we want; structlog will continue rendering
        # the dict for the underlying logger after we return.
        entry = {
            "ts": time.time(),
            "level": method_name,  # "info", "warning", etc.
            "event": event_dict.get("event", ""),
            "logger": event_dict.get("logger", ""),
            # Everything else from event_dict is extra context.
            "extra": {
                k: _safe(v)
                for k, v in event_dict.items()
                if k not in ("event", "logger", "timestamp", "level")
            },
        }
        buffer.append(entry)
        if bus_publish is not None:
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    loop.call_soon_threadsafe(_schedule_publish, bus_publish, entry)
            except RuntimeError:
                # No running loop (e.g. import-time logging). Drop silently.
                pass
        return event_dict

    return processor


def _schedule_publish(bus_publish: Any, entry: dict[str, Any]) -> None:
    """Helper: create the publish coroutine on the running loop."""
    import asyncio
    try:
        asyncio.create_task(bus_publish(LOG_TOPIC, entry))
    except RuntimeError:
        # Loop closed between schedule and call. Drop.
        pass


def _safe(v: Any) -> Any:
    """Best-effort JSON-safe coercion for log extras."""
    if isinstance(v, (str, int, float, bool, type(None))):
        return v
    if isinstance(v, (list, tuple)):
        return [_safe(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _safe(x) for k, x in v.items()}
    return repr(v)
