"""Speech-to-text via faster-whisper on CUDA.

Windows + NVIDIA. The 4090 has 24GB VRAM, which is plenty for large-v3 plus
everything else we run.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class TranscriptSegment:
    text: str
    start_seconds: float
    end_seconds: float
    avg_logprob: float | None = None
    no_speech_prob: float | None = None


class Transcriber:
    """Interface implemented by transcription/faster_whisper.py."""

    async def load(self) -> None:
        raise NotImplementedError

    async def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
    ) -> list[TranscriptSegment]:
        raise NotImplementedError

    async def unload(self) -> None:
        raise NotImplementedError
