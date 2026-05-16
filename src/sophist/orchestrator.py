"""Capture-to-analysis pipeline orchestrator."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Literal

import numpy as np
import structlog

from .analysis.types import Utterance
from .capture.vad import VadChunk, VadSegmenter
from .diarization.base import SpeakerSegment
from .diarization.speaker_registry import USER_LABEL
from .event_bus import Topics

if TYPE_CHECKING:
    from .capture.windows import WasapiCapture
    from .context import Context

logger = structlog.get_logger(__name__)

# Limit concurrent GPU work (diarization + transcription compete for VRAM).
# Shared across both capture streams — the cap is on total GPU pressure,
# not per stream.
_MAX_CONCURRENT_CHUNKS = 2

Source = Literal["loopback", "mic"]


class CaptureOrchestrator:
    """Owns the capture -> VAD -> diarize -> transcribe -> analyze lifecycle.

    Supports two parallel streams: a loopback stream (system audio, possibly
    several speakers, full diarize path) and an optional mic stream (the
    local user, known single speaker, skips diarization).
    """

    def __init__(self, ctx: Context) -> None:
        self._ctx = ctx
        self._tasks: list[asyncio.Task[None]] = []
        self._pending: set[asyncio.Task[None]] = set()
        self._sem: asyncio.Semaphore | None = None

    async def start(
        self,
        loopback_device_index: int | None,
        mic_device_index: int | None,
    ) -> None:
        # If already running, stop gracefully before restarting.
        if self._tasks and any(not t.done() for t in self._tasks):
            logger.info("orchestrator.restarting")
            await self.stop()

        ctx = self._ctx

        # Fresh capture session = fresh speaker table. The speakers from a
        # previous session are almost certainly different people, and keeping
        # their centroids would force-merge new voices into old identities.
        if ctx.speaker_registry is not None:
            ctx.speaker_registry.reset()
            # Pre-register the user's display name so the very first mic
            # utterance already carries "You" (or whatever the user configured)
            # rather than the raw "Speaker_USER" stable label.
            ctx.speaker_registry.rename(
                USER_LABEL, ctx.config.capture.mic_display_name
            )

        # Start the conversation synthesizer (periodic 'forest view' card).
        if ctx.synthesizer is not None:
            await ctx.synthesizer.start()

        self._sem = asyncio.Semaphore(_MAX_CONCURRENT_CHUNKS)
        self._tasks = []
        loopback_name = ""
        mic_name = ""

        # Loopback stream (the existing path, unchanged behavior).
        if ctx.capture_loopback is None or ctx.vad_loopback is None:
            raise RuntimeError("Loopback capture not initialized.")
        await ctx.capture_loopback.start(loopback_device_index)
        self._tasks.append(asyncio.create_task(
            self._stream_loop(ctx.capture_loopback, ctx.vad_loopback, "loopback")
        ))

        # Mic stream — optional. If the user didn't pick a device, leave it off.
        # If the device errors at open time (in use, unplugged), keep loopback
        # running and surface an actionable error.
        if mic_device_index is not None and ctx.capture_mic is not None and ctx.vad_mic is not None:
            try:
                await ctx.capture_mic.start(mic_device_index)
                self._tasks.append(asyncio.create_task(
                    self._stream_loop(ctx.capture_mic, ctx.vad_mic, "mic")
                ))
            except Exception as e:
                logger.warning("orchestrator.mic_start_failed", error=str(e))
                await ctx.bus.publish(Topics.ERROR, {
                    "source": "mic_capture",
                    "message": f"Mic capture failed; continuing without mic: {e}",
                })

        await ctx.bus.publish(
            Topics.CAPTURE_STATE,
            {
                "state": "listening",
                "device_name": loopback_name,
                "loopback_device_name": loopback_name,
                "mic_device_name": mic_name,
                "mic_enabled": mic_device_index is not None,
            },
        )

    async def stop(self) -> None:
        ctx = self._ctx
        if ctx.synthesizer is not None:
            await ctx.synthesizer.stop()
        # Drain any open turns so their analysis fires before we shut down.
        if ctx.turn_aggregator is not None:
            await ctx.turn_aggregator.stop()
        if ctx.capture_loopback is not None:
            await ctx.capture_loopback.stop()
        if ctx.capture_mic is not None:
            await ctx.capture_mic.stop()
        for t in self._tasks:
            if not t.done():
                t.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
            self._tasks = []
        # Cancel any in-flight chunk processing tasks.
        for t in self._pending:
            t.cancel()
        if self._pending:
            await asyncio.gather(*self._pending, return_exceptions=True)
            self._pending.clear()
        await ctx.bus.publish(
            Topics.CAPTURE_STATE,
            {"state": "stopped", "device_name": ""},
        )
        logger.info("orchestrator.stopped")

    async def _stream_loop(
        self,
        capture: WasapiCapture,
        vad: VadSegmenter,
        source: Source,
    ) -> None:
        ctx = self._ctx
        assert self._sem is not None
        assert ctx.transcriber is not None
        assert ctx.speaker_registry is not None
        assert ctx.pipeline is not None

        try:
            async for chunk in vad.segment(capture.frames()):
                # Spawn processing as a background task so the VAD loop
                # keeps consuming frames while GPU work runs.
                task = asyncio.create_task(
                    self._guarded_process(chunk, source, self._sem)
                )
                self._pending.add(task)
                task.add_done_callback(self._pending.discard)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("orchestrator.loop_error", source=source)
            await ctx.bus.publish(
                Topics.ERROR,
                {"source": "orchestrator", "message": f"{source} pipeline crashed."},
            )

    async def _guarded_process(
        self,
        chunk: VadChunk,
        source: Source,
        sem: asyncio.Semaphore,
    ) -> None:
        """Process a chunk with concurrency limit and error isolation."""
        async with sem:
            try:
                if source == "mic":
                    await self._process_mic_chunk(chunk.pcm)
                elif chunk.bypass_diarize:
                    await self._process_bypass(chunk.pcm)
                else:
                    await self._process_chunk(chunk.pcm)
            except Exception:
                logger.exception("orchestrator.chunk_error", source=source)

    async def _guarded_analyze(self, utterance: Utterance) -> None:
        """Run analysis on one utterance with error isolation.

        Spawned as a background task per segment (§3b) so the segment
        loop never waits for the LLM. The pipeline's rate limiter (P2)
        is safe under concurrent calls because asyncio is single-threaded
        and the check+record are synchronous.
        """
        ctx = self._ctx
        assert ctx.pipeline is not None
        try:
            await ctx.pipeline.handle_utterance(utterance)
        except Exception:
            logger.exception(
                "orchestrator.analysis_error",
                text=utterance.text[:80],
            )

    async def _process_chunk(self, chunk_bytes: bytes) -> None:
        ctx = self._ctx
        assert ctx.diarizer is not None
        assert ctx.transcriber is not None
        assert ctx.embedder is not None
        assert ctx.speaker_registry is not None
        assert ctx.pipeline is not None

        # Metrics: track diarize timing for the Pipeline tab (§5f).
        import time
        t_diar = time.monotonic()
        try:
            diar = await ctx.diarizer.diarize(chunk_bytes)
            segments = diar.segments
        except Exception:
            logger.exception("orchestrator.diarize_error")
            segments = []
        if ctx.metrics is not None:
            ctx.metrics.stage("diarize").record(time.monotonic() - t_diar)

        if not segments:
            return

        audio = np.frombuffer(chunk_bytes, dtype=np.float32).copy()
        sample_rate = 16000

        # Track text we've already emitted in this chunk so overlapping
        # speaker segments don't produce duplicate cards.
        emitted_texts: set[str] = set()

        for seg in segments:
            start_sample = int(seg.start_seconds * sample_rate)
            end_sample = int(seg.end_seconds * sample_rate)
            seg_audio = audio[start_sample:end_sample]

            # Skip segments under 0.6s — too short to transcribe meaningfully
            # and they produce noisy single-word output ("Oh.", "Yeah.").
            if len(seg_audio) < 9600:
                continue

            # Per-segment voice embedding. Computed from the actual segment
            # audio (not pyannote's per-cluster centroid), so the registry's
            # cosine match isn't poisoned by within-chunk clustering errors.
            try:
                embedding = await ctx.embedder.embed(seg_audio, sample_rate)
            except Exception:
                logger.exception("orchestrator.embed_error")
                embedding = None

            stable_label = ctx.speaker_registry.resolve_segment(seg, embedding)

            t_trans = time.monotonic()
            try:
                transcript_segments = await ctx.transcriber.transcribe(
                    seg_audio.tobytes()
                )
            except Exception:
                logger.exception("orchestrator.transcribe_error")
                continue
            if ctx.metrics is not None:
                ctx.metrics.stage("transcribe").record(time.monotonic() - t_trans)

            text = " ".join(s.text.strip() for s in transcript_segments).strip()
            # Filter trivial transcriptions that produce false-positive analysis.
            if len(text) < 10:
                continue

            # Dedupe overlapping/duplicate segments within this chunk.
            norm = text.lower()[:60]
            if norm in emitted_texts:
                continue
            emitted_texts.add(norm)

            display = ctx.speaker_registry.get_display_name(stable_label)
            utterance = Utterance(
                speaker_label=stable_label,
                display_name=display,
                text=text,
                duration_seconds=seg.end_seconds - seg.start_seconds,
                source="loopback",
            )

            await ctx.bus.publish(
                Topics.TRANSCRIPT_UTTERANCE,
                {
                    "id": str(utterance.id),
                    "speaker_label": utterance.speaker_label,
                    "display_name": utterance.display,
                    "text": utterance.text,
                    "timestamp": utterance.timestamp.isoformat(),
                    "source": utterance.source,
                },
            )

            # Route the utterance to the turn aggregator. The aggregator
            # buffers same-speaker chunks and fires analysis on the whole
            # turn — not on every fragment — once the speaker pauses or
            # someone else jumps in. The TRANSCRIPT_UTTERANCE event is
            # already published, so the UI renders the card immediately;
            # analysis lands on the speaker's most recent card when their
            # turn closes.
            if ctx.turn_aggregator is not None:
                await ctx.turn_aggregator.add(utterance)

        # Surface the latest registry state to the dev console (P5 §5d).
        # Published once per chunk after all segments resolve, so the
        # Speakers tab shows a consistent snapshot.
        await ctx.bus.publish(
            Topics.SPEAKER_CONFIDENCE,
            {"speakers": ctx.speaker_registry.snapshot()},
        )

    async def _process_bypass(self, chunk_bytes: bytes) -> None:
        """Fast path for chunks too short for stable diarization.

        Embeds the whole chunk as a single segment and lets the speaker
        registry resolve it (either a cosine match, the recency fallback,
        or — for genuinely new short speech — a fresh label). Transcribes
        the chunk as one utterance. Saves the chunk from being dropped
        without paying the diarizer's stability tax on bad input.
        """
        ctx = self._ctx
        assert ctx.transcriber is not None
        assert ctx.embedder is not None
        assert ctx.speaker_registry is not None
        assert ctx.pipeline is not None

        import time
        sample_rate = 16000
        audio = np.frombuffer(chunk_bytes, dtype=np.float32).copy()
        duration_s = len(audio) / float(sample_rate)

        # Embed once over the whole bypass chunk.
        try:
            embedding = await ctx.embedder.embed(audio, sample_rate)
        except Exception:
            logger.exception("orchestrator.bypass_embed_error")
            embedding = None

        # Synthetic single-segment span. Pass noisy=True so the registry
        # uses the strict-threshold + recency-fallback path regardless of
        # nominal duration — bypass chunks are by definition audio we
        # didn't trust enough for full diarization, so we shouldn't let
        # their embedding spawn a phantom speaker on a single weak match.
        seg = SpeakerSegment(
            speaker_label="BYPASS",
            start_seconds=0.0,
            end_seconds=duration_s,
        )
        stable_label = ctx.speaker_registry.resolve_segment(seg, embedding, noisy=True)

        t_trans = time.monotonic()
        try:
            transcript_segments = await ctx.transcriber.transcribe(chunk_bytes)
        except Exception:
            logger.exception("orchestrator.bypass_transcribe_error")
            return
        if ctx.metrics is not None:
            ctx.metrics.stage("transcribe").record(time.monotonic() - t_trans)

        text = " ".join(s.text.strip() for s in transcript_segments).strip()
        if len(text) < 10:
            # No useful text — bail without publishing.
            return

        display = ctx.speaker_registry.get_display_name(stable_label)
        utterance = Utterance(
            speaker_label=stable_label,
            display_name=display,
            text=text,
            duration_seconds=duration_s,
            source="loopback",
        )

        await ctx.bus.publish(
            Topics.TRANSCRIPT_UTTERANCE,
            {
                "id": str(utterance.id),
                "speaker_label": utterance.speaker_label,
                "display_name": utterance.display,
                "text": utterance.text,
                "timestamp": utterance.timestamp.isoformat(),
                "source": utterance.source,
            },
        )

        # Route through the turn aggregator (same path as the full-chunk
        # flow) so bypass utterances get folded into the same turn as
        # their neighboring full-chunk utterances when continuous.
        if ctx.turn_aggregator is not None:
            await ctx.turn_aggregator.add(utterance)

        await ctx.bus.publish(
            Topics.SPEAKER_CONFIDENCE,
            {"speakers": ctx.speaker_registry.snapshot()},
        )

    async def _process_mic_chunk(self, chunk_bytes: bytes) -> None:
        """Mic path: known single speaker (the local user). Skip diarize and
        registry-resolve entirely; seed the user's centroid so loopback echo
        matches to Speaker_USER instead of spawning a phantom speaker.
        """
        ctx = self._ctx
        assert ctx.transcriber is not None
        assert ctx.speaker_registry is not None
        assert ctx.pipeline is not None

        import time
        sample_rate = 16000
        audio = np.frombuffer(chunk_bytes, dtype=np.float32).copy()
        duration_s = len(audio) / float(sample_rate)

        # Seed the registry's USER centroid so the loopback diarizer matches
        # the user's own voice (e.g. via sidetone or call-app echo) to the
        # same label rather than minting Speaker_B/C/...
        if ctx.embedder is not None:
            try:
                embedding = await ctx.embedder.embed(audio, sample_rate)
                if embedding is not None:
                    ctx.speaker_registry.seed_user(embedding)
            except Exception:
                logger.exception("orchestrator.mic_embed_error")

        t_trans = time.monotonic()
        try:
            transcript_segments = await ctx.transcriber.transcribe(chunk_bytes)
        except Exception:
            logger.exception("orchestrator.mic_transcribe_error")
            return
        if ctx.metrics is not None:
            ctx.metrics.stage("transcribe").record(time.monotonic() - t_trans)

        text = " ".join(s.text.strip() for s in transcript_segments).strip()
        if len(text) < 10:
            return

        display = ctx.speaker_registry.get_display_name(USER_LABEL)
        utterance = Utterance(
            speaker_label=USER_LABEL,
            display_name=display,
            text=text,
            duration_seconds=duration_s,
            source="mic",
        )

        await ctx.bus.publish(
            Topics.TRANSCRIPT_UTTERANCE,
            {
                "id": str(utterance.id),
                "speaker_label": utterance.speaker_label,
                "display_name": utterance.display,
                "text": utterance.text,
                "timestamp": utterance.timestamp.isoformat(),
                "source": utterance.source,
            },
        )

        if ctx.turn_aggregator is not None:
            await ctx.turn_aggregator.add(utterance)

        await ctx.bus.publish(
            Topics.SPEAKER_CONFIDENCE,
            {"speakers": ctx.speaker_registry.snapshot()},
        )
