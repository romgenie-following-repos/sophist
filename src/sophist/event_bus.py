"""Async in-memory pub/sub.

All cross-module events flow through here. WebSocket handler subscribes
to forward events to the browser; analysis pipeline subscribes to transcript
events; etc.

Single-process v1. If we ever go multi-process, swap for Redis/NATS.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class Event:
    topic: str
    payload: dict[str, Any]


class EventBus:
    def __init__(self) -> None:
        self._topic_queues: dict[str, list[asyncio.Queue[Event]]] = defaultdict(list)
        self._wildcard_queues: list[asyncio.Queue[Event]] = []
        self._lock = asyncio.Lock()

    async def publish(self, topic: str, payload: dict[str, Any]) -> None:
        event = Event(topic=topic, payload=payload)
        async with self._lock:
            queues = list(self._topic_queues.get(topic, ())) + list(self._wildcard_queues)
        for q in queues:
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                logger.warning("event_bus.queue_full", topic=topic)

    async def subscribe(
        self,
        topics: list[str] | None = None,
        maxsize: int = 256,
    ) -> AsyncIterator[Event]:
        """Subscribe to specific topics, or all if topics is None."""
        queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=maxsize)
        async with self._lock:
            if topics is None:
                self._wildcard_queues.append(queue)
            else:
                for t in topics:
                    self._topic_queues[t].append(queue)
        try:
            while True:
                yield await queue.get()
        finally:
            async with self._lock:
                if topics is None:
                    self._wildcard_queues.remove(queue)
                else:
                    for t in topics:
                        if queue in self._topic_queues[t]:
                            self._topic_queues[t].remove(queue)


class Topics:
    TRANSCRIPT_UTTERANCE = "transcript.utterance"
    ANALYSIS_RESULT = "analysis.result"
    ANALYSIS_FALLACY = "analysis.fallacy_hit"
    ANALYSIS_COUNTER = "analysis.counter"
    ANALYSIS_TALKING_POINT = "analysis.talking_point"
    ANALYSIS_CONCESSION = "analysis.concession"
    PERSONA_CHANGED = "persona.changed"
    SPEAKER_RENAMED = "speaker.renamed"
    SPEAKER_CONFIDENCE = "speaker.confidence_update"
    CAPTURE_STATE = "capture.state"
    ERROR = "error"
    # Dev console event types (P5)
    LOG_ENTRY = "log.entry"
    LLM_CALL_STARTED = "llm.call_started"
    LLM_CALL_FINISHED = "llm.call_finished"
    LLM_CALL_SKIPPED = "llm.call_skipped"
    PIPELINE_METRICS = "pipeline.stage_metrics"
    CONVERSATION_SYNTHESIS = "conversation.synthesis"
    # Fired by TurnAggregator when a turn is flushed (analyzed or skipped).
    # Payload: {utterance_ids: list[str], analyzed: bool, reason: str | None}.
    # Lets the UI clear the "analyzing…" shimmer on cards that won't
    # receive their own analysis result (skipped turns, or middle cards
    # in a multi-utterance analyzed turn).
    TURN_AGGREGATED = "turn.aggregated"
