"""Turn-level analysis aggregator.

The per-chunk pipeline analyzes each VAD chunk in isolation. With VAD
chunking on 0.8s silence, a continuous thought often gets split across
multiple chunks, and the LLM judges the first half as "vague" without
seeing the speaker's full point.

The aggregator buffers same-speaker utterances into a logical "turn" and
fires analysis on the combined text when the turn closes. A turn closes
on (a) a different speaker, (b) silence longer than turn_silence_seconds,
or (c) the hard turn_max_seconds cap. Turns under turn_min_words skip LLM
analysis entirely (chit-chat filter).

UI behavior is unchanged: each TRANSCRIPT_UTTERANCE event still publishes
immediately. The analysis result is attached to the LAST utterance in
the turn (the speaker's most recent card), so the analysis visually
appears on the card where the speaker's turn ended.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import structlog

from ..config import AnalysisConfig
from ..event_bus import EventBus, Topics
from .pipeline import AnalysisPipeline
from .types import Utterance

logger = structlog.get_logger(__name__)


@dataclass
class _Turn:
    speaker_label: str
    utterances: list[Utterance] = field(default_factory=list)
    started_monotonic: float = 0.0
    silence_task: asyncio.Task[None] | None = None


@dataclass
class TurnAggregator:
    config: AnalysisConfig
    pipeline: AnalysisPipeline
    bus: EventBus | None = None  # for publishing TURN_AGGREGATED to the UI
    # Injectable monotonic clock for tests; default is time.monotonic.
    clock: Callable[[], float] = field(default=time.monotonic)
    _turns: dict[str, _Turn] = field(default_factory=dict)
    # Most recent speaker that received an utterance — drives the
    # speaker-change flush.
    _active_speaker: str | None = None
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # Background analysis tasks fired by turn flushes. Tracked so stop()
    # can await them rather than leaving orphan futures.
    _pending: set[asyncio.Task[None]] = field(default_factory=set)

    async def add(self, utterance: Utterance) -> None:
        """Buffer an utterance into its speaker's active turn.

        If the speaker changed, flush the previous turn first so the LLM
        analyzes a complete thought rather than a fragment + the first
        word of the rebuttal. If the current turn has exceeded the hard
        cap, flush it and start the new utterance in a fresh turn —
        don't bundle the new one into the over-cap flush.
        """
        async with self._lock:
            # Speaker change: close any prior speaker's open turn.
            if (
                self._active_speaker is not None
                and self._active_speaker != utterance.speaker_label
                and self._active_speaker in self._turns
            ):
                self._spawn_flush(self._active_speaker)

            self._active_speaker = utterance.speaker_label

            # Hard cap check on the EXISTING turn — before we append the new
            # utterance. If exceeded, flush the existing turn cleanly and
            # let the new utterance start a fresh one.
            existing = self._turns.get(utterance.speaker_label)
            if (
                existing is not None
                and self.clock() - existing.started_monotonic >= self.config.turn_max_seconds
            ):
                self._spawn_flush(utterance.speaker_label)
                existing = None  # _spawn_flush pops it from self._turns

            # Get-or-create the turn for this speaker.
            turn = self._turns.get(utterance.speaker_label)
            if turn is None:
                turn = _Turn(
                    speaker_label=utterance.speaker_label,
                    started_monotonic=self.clock(),
                )
                self._turns[utterance.speaker_label] = turn
            turn.utterances.append(utterance)

            # Reset silence-flush schedule.
            if turn.silence_task is not None and not turn.silence_task.done():
                turn.silence_task.cancel()
            turn.silence_task = asyncio.create_task(
                self._silence_flush(utterance.speaker_label)
            )

    async def stop(self) -> None:
        """Flush all open turns and wait for in-flight analyses to finish."""
        async with self._lock:
            for label in list(self._turns):
                self._spawn_flush(label)
        if self._pending:
            await asyncio.gather(*self._pending, return_exceptions=True)
            self._pending.clear()

    # --- internal ---

    def _spawn_flush(self, speaker_label: str) -> None:
        """Take ownership of the turn's utterances and fire analysis as a
        background task. Caller must hold self._lock."""
        turn = self._turns.pop(speaker_label, None)
        if turn is None or not turn.utterances:
            return
        if turn.silence_task is not None and not turn.silence_task.done():
            turn.silence_task.cancel()

        task = asyncio.create_task(self._flush_and_analyze(turn))
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)

    async def _silence_flush(self, speaker_label: str) -> None:
        """Background task: after turn_silence_seconds of inactivity, close
        the turn. Cancelled by new utterances from the same speaker."""
        try:
            await asyncio.sleep(self.config.turn_silence_seconds)
        except asyncio.CancelledError:
            return
        async with self._lock:
            if speaker_label in self._turns:
                self._spawn_flush(speaker_label)

    async def _flush_and_analyze(self, turn: _Turn) -> None:
        """Build a synthetic 'whole-turn' utterance and route it to the
        analysis pipeline. Always publishes a TURN_AGGREGATED event so
        the UI can clear 'analyzing…' shimmer on cards that won't get
        their own analysis result. Errors here must not bubble up."""
        utterance_ids = [str(u.id) for u in turn.utterances]
        try:
            combined = " ".join(u.text.strip() for u in turn.utterances).strip()
            word_count = len(combined.split())

            if word_count < self.config.turn_min_words:
                logger.debug(
                    "turn_aggregator.skipped_short",
                    speaker=turn.speaker_label,
                    words=word_count,
                    utterances=len(turn.utterances),
                )
                await self._publish_aggregated(
                    utterance_ids, analyzed=False, reason="below_min_words",
                )
                return

            # Attach analysis to the speaker's most recent card so the user
            # sees the LLM result land on the card they just finished.
            last = turn.utterances[-1]
            turn_utterance = replace(last, text=combined)

            logger.info(
                "turn_aggregator.analyzing",
                speaker=turn.speaker_label,
                utterances=len(turn.utterances),
                words=word_count,
                duration_s=round(self.clock() - turn.started_monotonic, 2),
            )
            # Announce the turn BEFORE running the analysis — earlier cards
            # in the turn can drop their shimmer immediately, while the
            # last card stays 'analyzing' until analysis.result lands.
            await self._publish_aggregated(utterance_ids, analyzed=True, reason=None)
            await self.pipeline.handle_utterance(turn_utterance)
        except Exception:
            logger.exception(
                "turn_aggregator.analyze_error",
                speaker=turn.speaker_label,
            )

    async def _publish_aggregated(
        self,
        utterance_ids: list[str],
        *,
        analyzed: bool,
        reason: str | None,
    ) -> None:
        if self.bus is None:
            return
        try:
            await self.bus.publish(
                Topics.TURN_AGGREGATED,
                {
                    "utterance_ids": utterance_ids,
                    "analyzed": analyzed,
                    "reason": reason,
                },
            )
        except Exception:
            logger.exception("turn_aggregator.publish_error")
