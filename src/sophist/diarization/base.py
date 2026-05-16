"""Speaker diarization protocol + speaker label registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True, slots=True)
class SpeakerSegment:
    speaker_label: str    # e.g. "Speaker_A"
    start_seconds: float
    end_seconds: float


@dataclass(frozen=True, slots=True)
class DiarizationResult:
    segments: list[SpeakerSegment]
    # Map raw speaker label -> embedding vector. Empty if embeddings disabled.
    embeddings: dict[str, np.ndarray]


class Diarizer(Protocol):
    """Apply speaker diarization to an audio chunk.

    Returns segments + per-speaker embeddings. The embeddings let the
    speaker registry maintain stable identity across chunks using cosine
    similarity instead of brittle temporal-continuity heuristics.
    """

    async def load(self) -> None: ...
    async def diarize(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
    ) -> DiarizationResult: ...
    async def unload(self) -> None: ...
