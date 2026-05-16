"""Stage metrics for the dev console Pipeline tab.

Tracks rolling per-stage timing and throughput. A background publisher
emits a `pipeline.stage_metrics` event at 2Hz so the dev console can show
live health bars without polling.

Each stage records:
- `record(duration_seconds)` — called on every operation
- The collector computes mean and rolling utilization over the last 30s.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from ..event_bus import EventBus, Topics

# Rolling window over which utilization is computed.
_WINDOW_SECONDS = 30.0
# Publish interval — issues.md / dev-console.md spec calls for 2Hz.
_PUBLISH_INTERVAL_SECONDS = 0.5


@dataclass
class StageStats:
    """Per-stage rolling stats. Operations are recorded with their duration;
    a (start_time, duration) tuple goes in the deque, then we evict aged
    entries on each query."""
    durations: deque[tuple[float, float]] = field(
        default_factory=lambda: deque(maxlen=1024)
    )
    # Free-form key/value extras a stage can set (e.g. queue depth, device name).
    info: dict[str, Any] = field(default_factory=dict)

    def record(self, duration: float, *, now: float | None = None) -> None:
        ts = now if now is not None else time.monotonic()
        self.durations.append((ts, duration))

    def set_info(self, **kwargs: Any) -> None:
        self.info.update(kwargs)

    def snapshot(self, now: float | None = None) -> dict[str, Any]:
        if now is None:
            now = time.monotonic()
        cutoff = now - _WINDOW_SECONDS
        # Evict aged entries.
        while self.durations and self.durations[0][0] < cutoff:
            self.durations.popleft()
        n = len(self.durations)
        total = sum(d for (_, d) in self.durations)
        avg = (total / n) if n else 0.0
        # Utilization = fraction of wall time spent processing.
        utilization = min(1.0, total / _WINDOW_SECONDS) if _WINDOW_SECONDS > 0 else 0.0
        per_minute = (n / _WINDOW_SECONDS) * 60.0
        return {
            "count": n,
            "avg_s": round(avg, 3),
            "utilization": round(utilization, 3),
            "per_minute": round(per_minute, 1),
            "info": dict(self.info),
        }


class MetricsCollector:
    """Aggregates per-stage stats and publishes them periodically."""

    def __init__(self, bus: EventBus) -> None:
        self._bus = bus
        self._stages: dict[str, StageStats] = {}
        self._task: asyncio.Task[None] | None = None

    def stage(self, name: str) -> StageStats:
        if name not in self._stages:
            self._stages[name] = StageStats()
        return self._stages[name]

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        return {
            name: s.snapshot(now=now)
            for name, s in self._stages.items()
        }

    async def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._task = asyncio.create_task(self._publish_loop())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    async def _publish_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(_PUBLISH_INTERVAL_SECONDS)
                await self._bus.publish(
                    Topics.PIPELINE_METRICS,
                    {"stages": self.snapshot()},
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                # Don't let a publish failure kill the loop.
                pass
