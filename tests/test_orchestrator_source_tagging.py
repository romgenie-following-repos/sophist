"""Tests for the orchestrator's mic chunk path.

The mic path skips diarization, uses the reserved Speaker_USER label, and
tags utterances with source="mic". This file pins those invariants — a
regression here would mean the mic stream's utterances either get diarized
(wasting GPU) or attributed to the wrong speaker.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from sophist.diarization.speaker_registry import USER_LABEL, SpeakerRegistry
from sophist.event_bus import Topics
from sophist.orchestrator import CaptureOrchestrator


def _make_ctx() -> SimpleNamespace:
    """Stub Context with just the fields _process_mic_chunk reads."""
    bus = SimpleNamespace(publish=AsyncMock())

    # Real registry — exercises seed_user + get_display_name for free.
    speaker_registry = SpeakerRegistry()
    speaker_registry.rename(USER_LABEL, "You")

    transcript_seg = SimpleNamespace(text="this is what the user said into their mic")
    transcriber = SimpleNamespace(transcribe=AsyncMock(return_value=[transcript_seg]))

    embedder = SimpleNamespace(
        embed=AsyncMock(return_value=np.array([1.0, 0.0, 0.0], dtype=np.float32))
    )

    turn_aggregator = SimpleNamespace(add=AsyncMock())

    return SimpleNamespace(
        bus=bus,
        speaker_registry=speaker_registry,
        transcriber=transcriber,
        embedder=embedder,
        turn_aggregator=turn_aggregator,
        pipeline=MagicMock(),  # only asserted-on by `assert ctx.pipeline is not None`
        metrics=None,
    )


def _silence_chunk_bytes(duration_s: float = 3.0, sample_rate: int = 16000) -> bytes:
    samples = np.zeros(int(duration_s * sample_rate), dtype=np.float32)
    return samples.tobytes()


@pytest.mark.asyncio
async def test_mic_chunk_emits_user_label_and_mic_source():
    ctx = _make_ctx()
    orch = CaptureOrchestrator(ctx)  # type: ignore[arg-type]

    await orch._process_mic_chunk(_silence_chunk_bytes())

    # The transcript.utterance bus payload should be tagged correctly.
    publish_calls = ctx.bus.publish.await_args_list
    transcript_calls = [c for c in publish_calls if c.args[0] == Topics.TRANSCRIPT_UTTERANCE]
    assert len(transcript_calls) == 1, "Exactly one transcript event per mic chunk"
    payload = transcript_calls[0].args[1]
    assert payload["speaker_label"] == USER_LABEL
    assert payload["source"] == "mic"
    assert payload["display_name"] == "You"


@pytest.mark.asyncio
async def test_mic_chunk_seeds_user_centroid():
    ctx = _make_ctx()
    orch = CaptureOrchestrator(ctx)  # type: ignore[arg-type]

    await orch._process_mic_chunk(_silence_chunk_bytes())

    # seed_user should have created the reserved centroid.
    assert USER_LABEL in ctx.speaker_registry._centroids


@pytest.mark.asyncio
async def test_mic_chunk_routes_through_turn_aggregator():
    ctx = _make_ctx()
    orch = CaptureOrchestrator(ctx)  # type: ignore[arg-type]

    await orch._process_mic_chunk(_silence_chunk_bytes())

    assert ctx.turn_aggregator.add.await_count == 1
    utterance = ctx.turn_aggregator.add.await_args.args[0]
    assert utterance.speaker_label == USER_LABEL
    assert utterance.source == "mic"
    assert utterance.display_name == "You"


@pytest.mark.asyncio
async def test_mic_chunk_skips_when_transcription_is_trivial():
    """The 10-char floor guards against single-word noise (\"Oh.\", \"Yeah.\")
    being emitted as mic utterances. Same floor as the loopback paths."""
    ctx = _make_ctx()
    # Trivial transcription — under the 10-char floor.
    ctx.transcriber.transcribe = AsyncMock(return_value=[SimpleNamespace(text="Yeah.")])
    orch = CaptureOrchestrator(ctx)  # type: ignore[arg-type]

    await orch._process_mic_chunk(_silence_chunk_bytes())

    assert ctx.turn_aggregator.add.await_count == 0
    transcript_calls = [c for c in ctx.bus.publish.await_args_list
                        if c.args[0] == Topics.TRANSCRIPT_UTTERANCE]
    assert len(transcript_calls) == 0
