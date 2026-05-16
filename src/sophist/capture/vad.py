"""VAD-based utterance segmenter using silero-vad (CPU)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import structlog
import torch

from .base import AudioFrame

logger = structlog.get_logger(__name__)

SAMPLE_RATE = 16000
# Force-yield after this much continuous speech. Paired with the diarization
# minimum (see TranscriptionConfig.min_chunk_seconds), this gives pyannote a
# stable 3-10s window for diarization while bounding worst-case latency.
MAX_CHUNK_SECONDS = 10
CHECK_INTERVAL_FRAMES = 25  # ~500ms at 20ms per frame


@dataclass(frozen=True, slots=True)
class VadChunk:
    """A speech chunk emitted by the VAD.

    `bypass_diarize=True` means the chunk is too short for stable diarization
    (between min_bypass_seconds and min_chunk_seconds) and the orchestrator
    should skip the diarizer, embedding the chunk as a single segment.
    """

    pcm: bytes
    bypass_diarize: bool = False


class VadSegmenter:
    """Accumulates AudioFrames and yields speech chunks on silence boundaries."""

    def __init__(
        self,
        silence_threshold_seconds: float = 0.8,
        min_chunk_seconds: float = 3.0,
        min_bypass_seconds: float = 0.8,
    ) -> None:
        self._silence_threshold = silence_threshold_seconds
        self._min_chunk_bytes = int(min_chunk_seconds * SAMPLE_RATE * 4)
        self._min_bypass_bytes = int(min_bypass_seconds * SAMPLE_RATE * 4)
        self._model: Any | None = None
        self._get_speech_timestamps: Any = None

    def load(self) -> None:
        from silero_vad import load_silero_vad, get_speech_timestamps
        self._model = load_silero_vad()
        self._get_speech_timestamps = get_speech_timestamps
        logger.info("vad.loaded", device="cpu")

    async def segment(
        self,
        frames: AsyncIterator[AudioFrame],
    ) -> AsyncIterator[VadChunk]:
        """Yield speech chunks. Long chunks go through full diarization; short
        ones (between min_bypass and min_chunk) are emitted with bypass_diarize
        so the orchestrator can skip the diarizer. Sub-min_bypass noise is
        still dropped."""
        if self._model is None:
            raise RuntimeError("VAD not loaded. Call load() first.")

        model = self._model
        get_speech_timestamps = self._get_speech_timestamps
        buffer = bytearray()
        frame_count = 0
        speech_active = False
        loop = asyncio.get_running_loop()

        async for frame in frames:
            buffer.extend(frame.pcm)
            frame_count += 1

            max_bytes = MAX_CHUNK_SECONDS * SAMPLE_RATE * 4  # float32
            if len(buffer) >= max_bytes:
                if speech_active:
                    logger.info("vad.chunk_force_yield", duration_s=MAX_CHUNK_SECONDS)
                    yield VadChunk(pcm=bytes(buffer), bypass_diarize=False)
                    buffer.clear()
                    frame_count = 0
                    speech_active = False
                    model.reset_states()
                    continue

            if frame_count % CHECK_INTERVAL_FRAMES != 0:
                continue

            # Run VAD inference in a thread to avoid blocking the event loop.
            # Copy the buffer so numpy doesn't hold a resize-blocking
            # reference to the mutable bytearray.
            audio = np.frombuffer(buffer, dtype=np.float32).copy()
            tensor = torch.from_numpy(audio)

            timestamps = await loop.run_in_executor(
                None,
                lambda t=tensor: get_speech_timestamps(
                    t,
                    model,
                    sampling_rate=SAMPLE_RATE,
                    return_seconds=True,
                ),
            )

            if not timestamps:
                if speech_active:
                    yield_chunk = self._yield_for(buffer)
                    if yield_chunk is not None:
                        yield yield_chunk
                    buffer.clear()
                    frame_count = 0
                    speech_active = False
                    model.reset_states()
                elif len(buffer) > max_bytes // 2:
                    buffer.clear()
                    frame_count = 0
                    model.reset_states()
                continue

            if not speech_active:
                logger.info("vad.speech_start")
            speech_active = True
            last_end = timestamps[-1]["end"]
            buffer_duration = len(buffer) / (SAMPLE_RATE * 4)
            silence_since_last = buffer_duration - last_end

            if silence_since_last >= self._silence_threshold:
                end_sample = int(last_end * SAMPLE_RATE)
                end_byte = end_sample * 4
                slice_buf = buffer[:end_byte]
                yield_chunk = self._yield_for(slice_buf)
                if yield_chunk is not None:
                    yield yield_chunk
                buffer = bytearray(buffer[end_byte:])
                frame_count = 0
                speech_active = False
                model.reset_states()

        if buffer and speech_active:
            final = self._yield_for(buffer)
            if final is not None:
                yield final

    def _yield_for(self, buf: bytes | bytearray) -> VadChunk | None:
        """Decide what to emit for a completed speech buffer.

        - >= min_chunk_bytes: normal chunk (full diarization)
        - >= min_bypass_bytes: bypass chunk (orchestrator skips diarize)
        - else: pure noise, drop
        """
        chunk_dur = len(buf) / (SAMPLE_RATE * 4)
        if len(buf) >= self._min_chunk_bytes:
            logger.info("vad.chunk_ready", duration_s=round(chunk_dur, 2))
            return VadChunk(pcm=bytes(buf), bypass_diarize=False)
        if len(buf) >= self._min_bypass_bytes:
            logger.info("vad.chunk_bypass", duration_s=round(chunk_dur, 2))
            return VadChunk(pcm=bytes(buf), bypass_diarize=True)
        logger.info("vad.chunk_dropped_short", duration_s=round(chunk_dur, 2))
        return None
