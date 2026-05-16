"""faster-whisper transcription backend (CUDA)."""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import structlog

from ..config import TranscriptionConfig
from .base import Transcriber, TranscriptSegment

logger = structlog.get_logger(__name__)


class FasterWhisperTranscriber(Transcriber):
    def __init__(self, config: TranscriptionConfig) -> None:
        self._config = config
        self._model: Any | None = None

    async def load(self) -> None:
        try:
            import torch
        except ImportError:
            raise RuntimeError("torch not found. Run: uv sync") from None

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available. Sophist requires an NVIDIA GPU. "
                "Install drivers + CUDA toolkit from "
                "https://developer.nvidia.com/cuda-downloads"
            )

        try:
            from faster_whisper import WhisperModel
        except ImportError:
            raise RuntimeError("faster-whisper not found. Run: uv sync") from None

        # We pass device="cuda" explicitly. faster-whisper will raise on
        # construction if CUDA isn't actually usable, so reaching the post-
        # load log line guarantees the model is on GPU — never silent CPU.
        loop = asyncio.get_running_loop()
        self._model = await loop.run_in_executor(
            None,
            lambda: WhisperModel(
                self._config.model,
                device="cuda",
                compute_type=self._config.compute_type,
            ),
        )

        device_name = torch.cuda.get_device_name(0)
        vram_mb = torch.cuda.memory_allocated() / 1024 / 1024
        logger.info(
            "transcriber.loaded",
            model=self._config.model,
            device="cuda:0",
            device_name=device_name,
            compute_type=self._config.compute_type,
            vram_mb=round(vram_mb, 1),
        )

    async def transcribe(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
    ) -> list[TranscriptSegment]:
        if self._model is None:
            raise RuntimeError("Transcriber not loaded. Call load() first.")

        audio = np.frombuffer(pcm_bytes, dtype=np.float32).copy()
        model = self._model
        cfg = self._config

        def _run() -> list[TranscriptSegment]:
            segments_iter, _info = model.transcribe(
                audio,
                language="en" if cfg.english_only else None,
                vad_filter=True,
                vad_parameters={
                    "min_silence_duration_ms": int(cfg.vad_silence_seconds * 1000),
                },
            )
            results: list[TranscriptSegment] = []
            for seg in segments_iter:
                if seg.no_speech_prob and seg.no_speech_prob > 0.6:
                    continue
                text = seg.text.strip()
                if not text:
                    continue
                results.append(
                    TranscriptSegment(
                        text=text,
                        start_seconds=seg.start,
                        end_seconds=seg.end,
                        avg_logprob=seg.avg_logprob,
                        no_speech_prob=seg.no_speech_prob,
                    )
                )
            return results

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _run)

    async def unload(self) -> None:
        self._model = None
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass
