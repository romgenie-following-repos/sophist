"""Conversation-level synthesis: 'forest, not trees' overview.

Subscribes to TRANSCRIPT_UTTERANCE, maintains a rolling buffer of recent
lines, and periodically asks the LLM to summarize what's actually being
discussed — including where the configured persona's side stands.

Publishes Topics.CONVERSATION_SYNTHESIS payloads:
    {
      "narrative": "neutral 3-4 sentence overview",
      "persona_state": "winning|losing|neutral|n/a",
      "next_move": "one-sentence suggestion or null",
      "generated_at": <iso timestamp>,
      "lines_seen": <int>,
    }
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime

import structlog

from ..config import AnalysisConfig
from ..event_bus import EventBus, Topics
from ..persona.store import PersonaStore
from .llm_analyzer import LLMAnalyzer

logger = structlog.get_logger(__name__)


@dataclass
class ConversationSynthesizer:
    config: AnalysisConfig
    bus: EventBus
    llm: LLMAnalyzer
    persona: PersonaStore
    _buffer: deque[dict] = field(default_factory=lambda: deque(maxlen=30))
    _listen_task: asyncio.Task[None] | None = None
    _loop_task: asyncio.Task[None] | None = None

    def __post_init__(self) -> None:
        # Resize buffer to match config (the dataclass default uses 30 as a
        # placeholder so the field has a known type at class-define time).
        self._buffer = deque(self._buffer, maxlen=self.config.synthesis_context_lines)

    async def start(self) -> None:
        if self.config.synthesis_interval_seconds <= 0:
            logger.info("synthesizer.disabled")
            return
        if self._listen_task is not None and not self._listen_task.done():
            await self.stop()
        self._buffer.clear()
        self._listen_task = asyncio.create_task(self._listen())
        self._loop_task = asyncio.create_task(self._loop())
        logger.info(
            "synthesizer.started",
            interval_s=self.config.synthesis_interval_seconds,
            context_lines=self.config.synthesis_context_lines,
        )

    async def stop(self) -> None:
        for task in (self._listen_task, self._loop_task):
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._listen_task = None
        self._loop_task = None

    async def _listen(self) -> None:
        """Maintain the rolling buffer from live transcript events."""
        try:
            async for ev in self.bus.subscribe(topics=[Topics.TRANSCRIPT_UTTERANCE]):
                p = ev.payload
                self._buffer.append({
                    "speaker": p.get("display_name") or p.get("speaker_label", "?"),
                    "text": p.get("text", ""),
                    "ts": p.get("timestamp", ""),
                })
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("synthesizer.listen_error")

    async def _loop(self) -> None:
        """Periodically synthesize and publish."""
        interval = self.config.synthesis_interval_seconds
        try:
            while True:
                await asyncio.sleep(interval)
                if len(self._buffer) < 3:
                    continue  # not enough material yet
                try:
                    result = await self.llm.generate_synthesis(
                        utterances=list(self._buffer),
                        persona=self.persona.active,
                    )
                except Exception:
                    logger.exception("synthesizer.generate_failed")
                    continue
                if not result:
                    continue
                result["generated_at"] = datetime.utcnow().isoformat()
                result["lines_seen"] = len(self._buffer)
                await self.bus.publish(Topics.CONVERSATION_SYNTHESIS, result)
        except asyncio.CancelledError:
            raise
