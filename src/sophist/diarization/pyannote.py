"""pyannote.audio speaker diarization on CUDA (Windows-only)."""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import structlog

from ..config import DiarizationConfig
from .base import DiarizationResult, Diarizer, SpeakerSegment

logger = structlog.get_logger(__name__)

# Drop diarized segments shorter than this. pyannote 3.1 will return
# sub-200ms blips that produce phantom speaker labels.
_MIN_SEGMENT_DURATION = 0.5
# Merge consecutive same-speaker segments whose gap is smaller than this.
# Short within-utterance pauses shouldn't create a new diarization segment.
_MERGE_GAP_SECONDS = 0.3


def _postprocess_segments(
    segments: list[SpeakerSegment],
) -> list[SpeakerSegment]:
    """Drop tiny segments and merge close same-speaker segments.

    pyannote 3.1 has no `min_duration_on`/`min_duration_off` knobs that
    we can set without re-instantiating the whole pipeline. Doing it
    after the fact is more robust and the user-visible effect is the same.
    """
    if not segments:
        return segments
    # First pass: merge consecutive same-speaker segments with small gaps.
    merged: list[SpeakerSegment] = []
    for seg in segments:
        if merged:
            last = merged[-1]
            gap = seg.start_seconds - last.end_seconds
            if (
                seg.speaker_label == last.speaker_label
                and 0 <= gap < _MERGE_GAP_SECONDS
            ):
                merged[-1] = SpeakerSegment(
                    speaker_label=last.speaker_label,
                    start_seconds=last.start_seconds,
                    end_seconds=seg.end_seconds,
                )
                continue
        merged.append(seg)
    # Second pass: drop any segment shorter than the floor.
    return [
        s for s in merged
        if (s.end_seconds - s.start_seconds) >= _MIN_SEGMENT_DURATION
    ]


class PyannoteDiarizer(Diarizer):
    def __init__(self, config: DiarizationConfig) -> None:
        self._config = config
        self._pipeline: Any | None = None

    async def load(self) -> None:
        if not self._config.hf_token or self._config.hf_token == "YOUR_HUGGINGFACE_TOKEN":
            raise RuntimeError(
                "diarization.hf_token is not set. Get a free token at "
                "https://huggingface.co/settings/tokens and accept the model terms at "
                "https://huggingface.co/pyannote/speaker-diarization-3.1"
            )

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

        # Patch huggingface_hub to accept deprecated `use_auth_token` kwarg
        # that pyannote 3.x still passes internally.
        from ._hf_compat import patch as _patch_hf
        _patch_hf()

        try:
            from pyannote.audio import Pipeline
        except ImportError:
            raise RuntimeError("pyannote.audio not found. Run: uv sync") from None

        token = self._config.hf_token

        def _load() -> Any:
            # PyTorch 2.6+ defaults weights_only=True in torch.load, but
            # pyannote 3.x checkpoints contain classes (TorchVersion,
            # Specifications, etc.) not in the safe-globals allowlist.
            # Patch torch.load to default weights_only=False for the
            # duration of the pipeline load — we trust pyannote's
            # official HuggingFace models.
            import functools
            _original_load = torch.load

            @functools.wraps(_original_load)
            def _patched_load(*args: Any, **kwargs: Any) -> Any:
                kwargs["weights_only"] = False
                return _original_load(*args, **kwargs)

            torch.load = _patched_load  # type: ignore[assignment]
            try:
                pipe = Pipeline.from_pretrained(
                    "pyannote/speaker-diarization-3.1",
                    use_auth_token=token,
                )
            finally:
                torch.load = _original_load  # type: ignore[assignment]
            pipe.to(torch.device("cuda"))
            return pipe

        loop = asyncio.get_running_loop()
        try:
            self._pipeline = await loop.run_in_executor(None, _load)
        except Exception as exc:
            msg = str(exc)
            logger.error("diarizer.load_failed", error=msg)
            if "401" in msg or "403" in msg or "gated" in msg.lower():
                raise RuntimeError(
                    "Hugging Face token was rejected. Check that your token is "
                    "valid and that you accepted the model terms at "
                    "https://huggingface.co/pyannote/speaker-diarization-3.1\n"
                    f"  Underlying error: {msg}"
                ) from exc
            raise

        import torch
        vram_mb = torch.cuda.memory_allocated() / 1024 / 1024
        logger.info("diarizer.loaded", vram_mb=round(vram_mb, 1))

    async def diarize(
        self,
        pcm_bytes: bytes,
        sample_rate: int = 16000,
    ) -> DiarizationResult:
        if self._pipeline is None:
            raise RuntimeError("Diarizer not loaded. Call load() first.")

        import torch

        audio = torch.from_numpy(
            np.frombuffer(pcm_bytes, dtype=np.float32).copy()
        ).unsqueeze(0)
        input_dict = {"waveform": audio, "sample_rate": sample_rate}
        pipeline = self._pipeline
        max_speakers = self._config.max_speakers

        def _run() -> DiarizationResult:
            params: dict[str, int] = {}
            if max_speakers is not None:
                params["max_speakers"] = max_speakers
            # return_embeddings=True gives a (num_speakers, dim) tensor of
            # per-speaker centroid embeddings in label order. We use these
            # for cross-chunk speaker identity matching.
            annotation, emb_tensor = pipeline(
                input_dict, return_embeddings=True, **params
            )
            segments: list[SpeakerSegment] = []
            for segment, _track, label in annotation.itertracks(yield_label=True):
                segments.append(
                    SpeakerSegment(
                        speaker_label=label,
                        start_seconds=segment.start,
                        end_seconds=segment.end,
                    )
                )
            segments.sort(key=lambda s: s.start_seconds)

            # Drop tiny segments and merge close same-speaker segments —
            # this is §1a from docs/issues.md.
            raw_count = len(segments)
            segments = _postprocess_segments(segments)
            if raw_count != len(segments):
                logger.debug(
                    "diarizer.postprocessed",
                    raw=raw_count,
                    kept=len(segments),
                )

            # Map labels to embeddings. pyannote yields labels in sorted order
            # via `annotation.labels()`. After post-processing some labels
            # may have been dropped (all their segments fell below the
            # duration floor); skip those.
            surviving_labels = {s.speaker_label for s in segments}
            embeddings: dict[str, np.ndarray] = {}
            if emb_tensor is not None:
                # emb_tensor is a numpy array or torch tensor depending on
                # pyannote version. Coerce to numpy.
                if hasattr(emb_tensor, "cpu"):
                    emb_array = emb_tensor.cpu().numpy()
                else:
                    emb_array = np.asarray(emb_tensor)
                for i, label in enumerate(annotation.labels()):
                    if label not in surviving_labels:
                        continue
                    if i < len(emb_array):
                        vec = emb_array[i]
                        # Skip degenerate embeddings (all NaN) which can
                        # happen for tiny segments.
                        if not np.isnan(vec).all():
                            embeddings[label] = vec
            return DiarizationResult(segments=segments, embeddings=embeddings)

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _run)

    async def unload(self) -> None:
        self._pipeline = None
        try:
            import torch
            torch.cuda.empty_cache()
        except ImportError:
            pass
