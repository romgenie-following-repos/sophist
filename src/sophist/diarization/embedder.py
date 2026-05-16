"""Per-segment speaker embeddings via pyannote/wespeaker-voxceleb-resnet34-LM.

This is the embedding model the 3.x diarization pipeline uses internally. We
load it standalone so we can compute one embedding per diarized segment
(directly from segment audio) instead of relying on pyannote's per-chunk
per-cluster centroids — which inherit pyannote's clustering errors and are
the root cause of the Speaker_A/B/C → Speaker_26/27/28 fragmentation.

Embeddings are ~256-dim vectors. Cosine similarity between two embeddings of
the same person typically lands above 0.75; different people fall below 0.5.
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import structlog

from ..config import DiarizationConfig

logger = structlog.get_logger(__name__)

# Below this we don't even try — the embedding will be too noisy to be useful.
# wespeaker's receptive field is ~250ms; anything under 400ms is unreliable.
_MIN_EMBED_SECONDS = 0.4


class SpeakerEmbedder:
    """Wraps the wespeaker embedding model in a per-segment inference API."""

    def __init__(self, config: DiarizationConfig) -> None:
        self._config = config
        self._inference: Any | None = None

    async def load(self) -> None:
        if not self._config.hf_token or self._config.hf_token == "YOUR_HUGGINGFACE_TOKEN":
            raise RuntimeError(
                "diarization.hf_token is not set. Get a free token at "
                "https://huggingface.co/settings/tokens and accept the model terms at "
                "https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM"
            )

        try:
            import torch
        except ImportError:
            raise RuntimeError("torch not found. Run: uv sync") from None

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available. Sophist requires an NVIDIA GPU."
            )

        # Reuse the huggingface_hub compat patch the diarizer applies.
        from ._hf_compat import patch as _patch_hf
        _patch_hf()

        try:
            from pyannote.audio import Inference, Model
        except ImportError:
            raise RuntimeError("pyannote.audio not found. Run: uv sync") from None

        token = self._config.hf_token

        def _load() -> Any:
            # Same torch.load weights_only=False workaround as the diarizer —
            # pyannote checkpoints contain classes outside the safe-globals list.
            import functools
            _original_load = torch.load

            @functools.wraps(_original_load)
            def _patched_load(*args: Any, **kwargs: Any) -> Any:
                kwargs["weights_only"] = False
                return _original_load(*args, **kwargs)

            torch.load = _patched_load  # type: ignore[assignment]
            try:
                model = Model.from_pretrained(
                    "pyannote/wespeaker-voxceleb-resnet34-LM",
                    use_auth_token=token,
                )
            finally:
                torch.load = _original_load  # type: ignore[assignment]
            model.to(torch.device("cuda"))
            # window="whole" tells Inference to compute a single embedding for
            # the entire input audio rather than sliding windows.
            return Inference(model, window="whole", device=torch.device("cuda"))

        loop = asyncio.get_running_loop()
        try:
            self._inference = await loop.run_in_executor(None, _load)
        except Exception as exc:
            msg = str(exc)
            logger.error("embedder.load_failed", error=msg)
            if "401" in msg or "403" in msg or "gated" in msg.lower():
                raise RuntimeError(
                    "Hugging Face token was rejected for the embedding model. "
                    "Accept the model terms at "
                    "https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM\n"
                    f"  Underlying error: {msg}"
                ) from exc
            raise

        vram_mb = torch.cuda.memory_allocated() / 1024 / 1024
        logger.info("embedder.loaded", vram_mb=round(vram_mb, 1))

    async def embed(
        self,
        pcm: np.ndarray,
        sample_rate: int = 16000,
    ) -> np.ndarray | None:
        """Compute a single embedding for the given audio.

        Returns None if the audio is too short to embed reliably (under ~400ms)
        or if the model produces a degenerate (NaN) output. Callers should
        treat None as 'no embedding signal — use the fallback path.'
        """
        if self._inference is None:
            raise RuntimeError("Embedder not loaded. Call load() first.")

        duration_s = len(pcm) / float(sample_rate)
        if duration_s < _MIN_EMBED_SECONDS:
            return None

        import torch

        inference = self._inference
        audio_tensor = torch.from_numpy(
            np.ascontiguousarray(pcm, dtype=np.float32)
        ).unsqueeze(0)

        def _run() -> np.ndarray | None:
            try:
                result = inference(
                    {"waveform": audio_tensor, "sample_rate": sample_rate}
                )
            except Exception as exc:
                logger.warning("embedder.embed_failed", error=str(exc), duration_s=duration_s)
                return None
            vec = np.asarray(result, dtype=np.float32)
            if vec.ndim > 1:
                vec = vec.reshape(-1)
            if vec.size == 0 or not np.isfinite(vec).all():
                return None
            return vec

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _run)

    async def unload(self) -> None:
        self._inference = None
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass
