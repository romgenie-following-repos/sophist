"""Tests for the orchestrator's mic chunk path.

The mic path skips diarization, uses the reserved Speaker_USER label, and
tags utterances with source="mic". This file pins those invariants — a
regression here would mean the mic stream's utterances either get diarized
(wasting GPU) or attributed to the wrong speaker.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from sophist.diarization.base import SpeakerSegment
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
        pipeline=object(),
        metrics=None,
    )


def _silence_chunk_bytes(duration_s: float = 3.0, sample_rate: int = 16000) -> bytes:
    samples = np.zeros(int(duration_s * sample_rate), dtype=np.float32)
    return samples.tobytes()


@pytest.mark.asyncio
async def test_mic_chunk_tags_routes_and_seeds_the_user_speech():
    ctx = _make_ctx()
    orch = CaptureOrchestrator(ctx)  # type: ignore[arg-type]

    await orch._process_mic_chunk(_silence_chunk_bytes())

    transcript_calls = [
        call for call in ctx.bus.publish.await_args_list
        if call.args[0] == Topics.TRANSCRIPT_UTTERANCE
    ]
    assert len(transcript_calls) == 1
    payload = transcript_calls[0].args[1]
    assert payload["speaker_label"] == USER_LABEL
    assert payload["source"] == "mic"
    assert payload["display_name"] == "You"

    ctx.turn_aggregator.add.assert_awaited_once()
    utterance = ctx.turn_aggregator.add.await_args.args[0]
    assert str(utterance.id) == payload["id"]
    assert utterance.text == payload["text"]
    assert utterance.speaker_label == payload["speaker_label"]
    assert utterance.source == payload["source"]
    assert utterance.display_name == payload["display_name"]

    echo = SpeakerSegment(speaker_label="loopback", start_seconds=0.0, end_seconds=3.0)
    assert ctx.speaker_registry.resolve_segment(echo, ctx.embedder.embed.return_value) == USER_LABEL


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
