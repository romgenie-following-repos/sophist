"""Tests for the turn aggregator.

The aggregator buffers same-speaker utterances and fires analysis on the
combined text when the turn closes (speaker change, silence, or hard cap).
These tests use a fake clock and a mock pipeline so timing is deterministic.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from sophist.analysis.turn_aggregator import TurnAggregator
from sophist.analysis.types import Utterance
from sophist.config import AnalysisConfig
from sophist.event_bus import EventBus, Topics


def _u(text: str, speaker: str = "Speaker_A") -> Utterance:
    return Utterance(id=uuid4(), speaker_label=speaker, display_name="", text=text)


class FakeClock:
    def __init__(self, t0: float = 1000.0) -> None:
        self.t = t0

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def _make_aggregator(
    *,
    silence: float = 8.0,
    max_seconds: float = 30.0,
    min_words: int = 8,
    bus: EventBus | None = None,
) -> tuple[TurnAggregator, MagicMock]:
    cfg = AnalysisConfig(
        turn_silence_seconds=silence,
        turn_max_seconds=max_seconds,
        turn_min_words=min_words,
    )
    pipeline = MagicMock()
    pipeline.handle_utterance = AsyncMock()
    clock = FakeClock()
    agg = TurnAggregator(config=cfg, pipeline=pipeline, bus=bus, clock=clock)
    return agg, pipeline


async def _drain_pending(agg: TurnAggregator) -> None:
    """Wait for any in-flight flush tasks to complete."""
    if agg._pending:
        await asyncio.gather(*list(agg._pending), return_exceptions=True)


async def test_speaker_change_flushes_previous_turn(tmp_path):
    """When a new speaker takes the floor, the previous speaker's turn must
    be flushed immediately — not held waiting for silence."""
    agg, pipeline = _make_aggregator(min_words=1)

    await agg.add(_u("first piece of the thought", speaker="Speaker_A"))
    await agg.add(_u("continuing the thought", speaker="Speaker_A"))
    await agg.add(_u("bob's response", speaker="Speaker_B"))

    await _drain_pending(agg)

    # Speaker_A's turn flushed when Speaker_B arrived.
    assert pipeline.handle_utterance.await_count == 1
    flushed = pipeline.handle_utterance.await_args_list[0].args[0]
    assert flushed.speaker_label == "Speaker_A"
    assert "first piece" in flushed.text
    assert "continuing the thought" in flushed.text


async def test_silence_timeout_flushes_open_turn(tmp_path):
    """After turn_silence_seconds of no new utterances, the open turn closes."""
    # Use a small real-time silence so the test runs in <100ms.
    agg, pipeline = _make_aggregator(silence=0.05, min_words=1)

    await agg.add(_u("Some longer thought from Alice.", speaker="Speaker_A"))
    # Wait past the silence threshold.
    await asyncio.sleep(0.1)
    await _drain_pending(agg)

    assert pipeline.handle_utterance.await_count == 1
    flushed = pipeline.handle_utterance.await_args_list[0].args[0]
    assert flushed.speaker_label == "Speaker_A"


async def test_silence_resets_on_new_utterance(tmp_path):
    """Within-turn pauses must not close the turn — only sustained silence."""
    agg, pipeline = _make_aggregator(silence=0.1, min_words=1)

    await agg.add(_u("First part", speaker="Speaker_A"))
    await asyncio.sleep(0.05)  # half the silence threshold
    await agg.add(_u("Second part", speaker="Speaker_A"))
    await asyncio.sleep(0.05)  # another half
    # Combined elapsed time exceeds silence threshold, but each pause was under it.
    # The turn should still be open.
    assert pipeline.handle_utterance.await_count == 0

    await asyncio.sleep(0.15)  # NOW exceed the threshold
    await _drain_pending(agg)
    assert pipeline.handle_utterance.await_count == 1


async def test_short_turn_below_min_words_skips_llm(tmp_path):
    """Chit-chat under turn_min_words gets transcribed but not analyzed."""
    agg, pipeline = _make_aggregator(silence=0.05, min_words=8)

    await agg.add(_u("Yo, it's good.", speaker="Speaker_A"))
    await asyncio.sleep(0.1)
    await _drain_pending(agg)

    assert pipeline.handle_utterance.await_count == 0


async def test_long_enough_turn_reaches_llm(tmp_path):
    """At or above turn_min_words, the turn fires analysis."""
    agg, pipeline = _make_aggregator(silence=0.05, min_words=8)

    await agg.add(_u(
        "We should ship the new payment flow before the merge freeze hits.",
        speaker="Speaker_A",
    ))
    await asyncio.sleep(0.1)
    await _drain_pending(agg)

    assert pipeline.handle_utterance.await_count == 1


async def test_max_seconds_cap_flushes_monologue(tmp_path):
    """A speaker who never pauses still gets analyzed periodically thanks
    to the hard duration cap."""
    agg, pipeline = _make_aggregator(silence=10.0, max_seconds=2.0, min_words=1)
    clock = agg.clock  # FakeClock

    await agg.add(_u("opening line of the long monologue", speaker="Speaker_A"))
    # Advance clock past the hard cap.
    clock.advance(3.0)
    # Next utterance arrives — should trigger the cap-flush before being
    # buffered into a fresh turn.
    await agg.add(_u("yet more material from the same speaker", speaker="Speaker_A"))
    await _drain_pending(agg)

    assert pipeline.handle_utterance.await_count == 1
    flushed = pipeline.handle_utterance.await_args_list[0].args[0]
    assert "opening line" in flushed.text
    # The "yet more material" should be in a fresh turn, not in the flushed one.
    assert "yet more material" not in flushed.text


async def test_combined_text_preserves_speaker_order(tmp_path):
    """The flushed utterance's text concatenates in order."""
    agg, pipeline = _make_aggregator(min_words=1)

    await agg.add(_u("alpha", speaker="Speaker_A"))
    await agg.add(_u("beta", speaker="Speaker_A"))
    await agg.add(_u("gamma", speaker="Speaker_A"))
    await agg.add(_u("response", speaker="Speaker_B"))  # triggers flush
    await _drain_pending(agg)

    flushed = pipeline.handle_utterance.await_args_list[0].args[0]
    assert flushed.text == "alpha beta gamma"


async def test_flushed_utterance_preserves_source_field(tmp_path):
    """The aggregator builds the combined turn-utterance via dataclasses.replace,
    which keeps every unspecified field. The new `source` field MUST survive
    that — a mic-source turn must remain mic-source when flushed, otherwise
    downstream consumers (UI styling, future dedupe) will see it as loopback."""
    agg, pipeline = _make_aggregator(min_words=1)

    mic_u1 = Utterance(id=uuid4(), speaker_label="Speaker_USER",
                       display_name="You", text="hello", source="mic")
    mic_u2 = Utterance(id=uuid4(), speaker_label="Speaker_USER",
                       display_name="You", text="world", source="mic")
    await agg.add(mic_u1)
    await agg.add(mic_u2)
    # Speaker change triggers the flush of the mic turn.
    await agg.add(_u("other party speaking now", speaker="Speaker_A"))
    await _drain_pending(agg)

    flushed = pipeline.handle_utterance.await_args_list[0].args[0]
    assert flushed.speaker_label == "Speaker_USER"
    assert flushed.source == "mic"


async def test_flushed_utterance_uses_last_id(tmp_path):
    """The analysis result must attach to the speaker's most recent card —
    so the synthetic turn-utterance carries the LAST chunk's UUID."""
    agg, pipeline = _make_aggregator(min_words=1)

    u1 = _u("first", speaker="Speaker_A")
    u2 = _u("second", speaker="Speaker_A")
    u3 = _u("third", speaker="Speaker_A")
    await agg.add(u1)
    await agg.add(u2)
    await agg.add(u3)
    await agg.add(_u("interrupt", speaker="Speaker_B"))
    await _drain_pending(agg)

    flushed = pipeline.handle_utterance.await_args_list[0].args[0]
    assert flushed.id == u3.id, "Analysis should attach to the LAST card in the turn"


async def test_stop_flushes_open_turns(tmp_path):
    """Calling stop() drains any open turns so analysis fires before shutdown."""
    agg, pipeline = _make_aggregator(silence=60.0, min_words=1)

    await agg.add(_u("hanging turn that hasn't hit silence", speaker="Speaker_A"))
    await agg.stop()

    assert pipeline.handle_utterance.await_count == 1


async def test_different_speakers_buffer_independently(tmp_path):
    """A speaker who briefly says something while another is in the middle
    of a turn should NOT contaminate the other speaker's turn."""
    agg, pipeline = _make_aggregator(min_words=1)

    await agg.add(_u("alice line 1", speaker="Speaker_A"))
    await agg.add(_u("bob interjects briefly", speaker="Speaker_B"))
    await _drain_pending(agg)

    # Alice's turn flushed when Bob spoke.
    assert pipeline.handle_utterance.await_count == 1
    flushed = pipeline.handle_utterance.await_args_list[0].args[0]
    assert flushed.text == "alice line 1"
    assert flushed.speaker_label == "Speaker_A"


async def test_publishes_turn_aggregated_event_for_analyzed_turn(tmp_path):
    """When a turn is analyzed, publish TURN_AGGREGATED with analyzed=True
    so the UI can clear the shimmer on earlier (non-final) cards."""
    bus = EventBus()
    agg, pipeline = _make_aggregator(min_words=1, bus=bus)

    events: list = []

    async def collect():
        async for ev in bus.subscribe(topics=[Topics.TURN_AGGREGATED]):
            events.append(ev.payload)
            return

    collector = asyncio.create_task(collect())
    await asyncio.sleep(0)  # let collector subscribe

    u1 = _u("first piece", speaker="Speaker_A")
    u2 = _u("second piece", speaker="Speaker_A")
    await agg.add(u1)
    await agg.add(u2)
    await agg.add(_u("bob interrupts", speaker="Speaker_B"))  # triggers Speaker_A flush
    await asyncio.wait_for(collector, timeout=1.0)
    await _drain_pending(agg)

    assert len(events) == 1
    payload = events[0]
    assert payload["analyzed"] is True
    assert payload["utterance_ids"] == [str(u1.id), str(u2.id)]


async def test_publishes_turn_aggregated_event_for_skipped_turn(tmp_path):
    """When a turn is skipped due to min_words, still publish the event
    (with analyzed=False) so the UI clears the shimmer on ALL cards in
    the turn — none are getting analysis."""
    bus = EventBus()
    agg, pipeline = _make_aggregator(silence=0.05, min_words=20, bus=bus)

    events: list = []

    async def collect():
        async for ev in bus.subscribe(topics=[Topics.TURN_AGGREGATED]):
            events.append(ev.payload)
            return

    collector = asyncio.create_task(collect())
    await asyncio.sleep(0)

    u1 = _u("Yeah.", speaker="Speaker_A")  # only 1 word, well under 20
    await agg.add(u1)
    await asyncio.sleep(0.1)  # let silence flush fire
    await asyncio.wait_for(collector, timeout=1.0)
    await _drain_pending(agg)

    assert len(events) == 1
    payload = events[0]
    assert payload["analyzed"] is False
    assert payload["reason"] == "below_min_words"
    assert payload["utterance_ids"] == [str(u1.id)]
    # And pipeline.handle_utterance was NOT called.
    assert pipeline.handle_utterance.await_count == 0


@pytest.fixture(autouse=True)
async def _cleanup_pending_tasks():
    """Make sure no test leaves background tasks dangling."""
    yield
    # Cancel any still-running tasks created during the test.
    for task in asyncio.all_tasks():
        if task is asyncio.current_task():
            continue
        if not task.done():
            task.cancel()
