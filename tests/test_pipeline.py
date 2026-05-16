"""Tests for AnalysisPipeline's rate limiter and call gating."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from sophist.analysis.pipeline import AnalysisPipeline
from sophist.analysis.regex_matcher import RegexMatcher
from sophist.analysis.types import AnalysisResult, Utterance
from sophist.config import AnalysisConfig, LLMConfig
from sophist.event_bus import EventBus
from sophist.persona.store import PersonaSnapshot, PersonaStore

BUILTIN = Path(__file__).resolve().parents[1] / "src" / "sophist" / "patterns" / "core.yaml"


def _u(text: str, speaker: str = "Speaker_A") -> Utterance:
    return Utterance(id=uuid4(), speaker_label=speaker, display_name="", text=text)


def _make_pipeline(
    *,
    max_per_minute: int,
    clock_fn,
    tmp_path: Path,
    max_concurrent: int = 32,
    cooldown: float = 0.0,
    llm_side_effect=None,
) -> tuple[AnalysisPipeline, MagicMock]:
    """Build a pipeline with a mock LLM analyzer so we can count calls
    without doing real HTTP requests.

    LLMAnalyzer uses slots=True (read-only attrs), so we substitute a
    MagicMock that matches the interface AnalysisPipeline actually uses:
    `.config` (with .context_window_lines) and `.analyze(...)` (awaitable).
    Existing rate-limit tests use max_concurrent=32 so concurrency never
    bites; the concurrency tests below override this.
    """
    cfg = AnalysisConfig(
        max_llm_calls_per_minute=max_per_minute,
        max_concurrent_llm_calls=max_concurrent,
        same_speaker_cooldown_seconds=cooldown,
    )
    bus = EventBus()
    matcher = RegexMatcher.from_files(BUILTIN)

    mock_llm = MagicMock()
    mock_llm.config = LLMConfig()
    if llm_side_effect is None:
        llm_side_effect = lambda target, **_: AnalysisResult(utterance_id=target.id)
    mock_llm.analyze = AsyncMock(side_effect=llm_side_effect)

    persona = PersonaStore(
        active=PersonaSnapshot(text="", strict_mode=False),
        history_path=tmp_path / "persona_history.yaml",
    )
    pipeline = AnalysisPipeline(
        config=cfg,
        bus=bus,
        matcher=matcher,
        llm=mock_llm,
        persona=persona,
        clock=clock_fn,
    )
    return pipeline, mock_llm.analyze


class FakeClock:
    """Monotonic clock stand-in. `advance(secs)` to jump time forward."""

    def __init__(self, t0: float = 1000.0) -> None:
        self.t = t0

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


async def test_rate_limiter_allows_n_calls(tmp_path):
    """The first N calls within a 60s window should all reach the LLM."""
    clock = FakeClock()
    pipeline, mock = _make_pipeline(max_per_minute=5, clock_fn=clock, tmp_path=tmp_path)

    for i in range(5):
        await pipeline.handle_utterance(_u(f"utterance {i}"))
        clock.advance(0.5)

    assert mock.await_count == 5


async def test_rate_limiter_rejects_after_budget_exhausted(tmp_path):
    """The N+1th call within a 60s window should be skipped."""
    clock = FakeClock()
    pipeline, mock = _make_pipeline(max_per_minute=3, clock_fn=clock, tmp_path=tmp_path)

    for i in range(5):
        await pipeline.handle_utterance(_u(f"utterance {i}"))
        clock.advance(0.5)

    # 3 allowed, 2 rate-limited.
    assert mock.await_count == 3


async def test_rate_limiter_recovers_after_window(tmp_path):
    """Old entries should be evicted from the rolling window."""
    clock = FakeClock()
    pipeline, mock = _make_pipeline(max_per_minute=2, clock_fn=clock, tmp_path=tmp_path)

    # Burn the budget.
    await pipeline.handle_utterance(_u("first"))
    await pipeline.handle_utterance(_u("second"))
    assert mock.await_count == 2

    # Still over budget within the window.
    await pipeline.handle_utterance(_u("third"))
    assert mock.await_count == 2  # rejected

    # Advance past the window — entries should expire.
    clock.advance(61.0)
    await pipeline.handle_utterance(_u("fourth"))
    assert mock.await_count == 3  # accepted again


async def test_rate_limiter_partial_window_eviction(tmp_path):
    """Only entries older than 60s should be evicted, not all of them."""
    clock = FakeClock()
    pipeline, mock = _make_pipeline(max_per_minute=2, clock_fn=clock, tmp_path=tmp_path)

    await pipeline.handle_utterance(_u("first"))    # at t=0
    clock.advance(30.0)
    await pipeline.handle_utterance(_u("second"))   # at t=30
    assert mock.await_count == 2

    # At t=31: window is [t-60, t] = [-29, 31]. Both calls still in window.
    clock.advance(1.0)
    await pipeline.handle_utterance(_u("third"))
    assert mock.await_count == 2  # rejected

    # At t=61: window is [1, 61]. Only the t=30 call still in window.
    clock.advance(30.0)
    await pipeline.handle_utterance(_u("fourth"))
    assert mock.await_count == 3  # accepted (one slot free)


async def test_low_confidence_candidates_reach_llm(tmp_path):
    """§2b: an utterance with only low-confidence regex hits must still
    trigger an LLM call (the LLM arbitrates). Previously they were dropped
    by the gating logic."""
    clock = FakeClock()
    pipeline, mock = _make_pipeline(max_per_minute=10, clock_fn=clock, tmp_path=tmp_path)

    # "obviously" is low-confidence (begging_the_question). With min_confidence=medium
    # there are no direct_hits, but candidate_ids() includes it.
    await pipeline.handle_utterance(_u("This is obviously the right call."))

    assert mock.await_count == 1
    # Confirm the LLM was given the candidate as a hint.
    call_kwargs = mock.await_args_list[0].kwargs
    assert "begging_the_question" in call_kwargs["regex_candidates"]


async def test_neutral_utterance_still_attempts_llm(tmp_path):
    """§2a coverage: even an utterance with no regex matches should reach
    the LLM as long as the budget allows. The old modulo logic skipped
    most of these; the new always-attempt path doesn't."""
    clock = FakeClock()
    pipeline, mock = _make_pipeline(max_per_minute=10, clock_fn=clock, tmp_path=tmp_path)

    await pipeline.handle_utterance(_u("Hi there, how are you today?"))

    assert mock.await_count == 1


# ---- Concurrency cap tests ----
# These exercise the second wall: the pipeline must never let more than
# max_concurrent_llm_calls reach Ollama simultaneously, otherwise calls pile
# up at Ollama's internal queue and individual httpx.post calls time out.

async def test_concurrency_cap_serializes_simultaneous_calls(tmp_path):
    """Two concurrent handle_utterance calls with max_concurrent=1: the
    second must skip with reason=overloaded rather than queue."""
    clock = FakeClock()
    release = asyncio.Event()
    inflight_peak = 0
    inflight_now = 0

    async def slow_llm(target, **_):
        nonlocal inflight_peak, inflight_now
        inflight_now += 1
        inflight_peak = max(inflight_peak, inflight_now)
        try:
            await release.wait()
            return AnalysisResult(utterance_id=target.id)
        finally:
            inflight_now -= 1

    pipeline, mock = _make_pipeline(
        max_per_minute=100,
        max_concurrent=1,
        clock_fn=clock,
        tmp_path=tmp_path,
        llm_side_effect=slow_llm,
    )

    # Fire two concurrent calls. The second hits the cap and must skip.
    t1 = asyncio.create_task(pipeline.handle_utterance(_u("first")))
    # Yield so t1 enters self.llm.analyze and increments the in-flight counter.
    await asyncio.sleep(0)
    t2 = asyncio.create_task(pipeline.handle_utterance(_u("second")))
    await asyncio.sleep(0)

    # Let the first call finish.
    release.set()
    await asyncio.gather(t1, t2)

    assert inflight_peak == 1, "concurrency cap allowed simultaneous in-flight calls"
    assert mock.await_count == 1, "second call should have been skipped, not queued"


async def test_concurrency_cap_recovers_after_inflight_finishes(tmp_path):
    """After an in-flight call finishes, the next call should be accepted."""
    clock = FakeClock()
    pipeline, mock = _make_pipeline(
        max_per_minute=100, max_concurrent=1, clock_fn=clock, tmp_path=tmp_path,
    )

    await pipeline.handle_utterance(_u("first"))   # finishes synchronously (mock)
    await pipeline.handle_utterance(_u("second"))  # in-flight is back to 0
    assert mock.await_count == 2


async def test_overloaded_skip_publishes_distinct_reason(tmp_path):
    """A concurrency-cap skip should report reason='overloaded', not
    'rate_limited'. Distinct reasons make the dev console debuggable."""
    clock = FakeClock()
    release = asyncio.Event()

    async def slow_llm(target, **_):
        await release.wait()
        return AnalysisResult(utterance_id=target.id)

    pipeline, _mock = _make_pipeline(
        max_per_minute=100,
        max_concurrent=1,
        clock_fn=clock,
        tmp_path=tmp_path,
        llm_side_effect=slow_llm,
    )

    # Subscribe to LLM_CALL_SKIPPED events before firing.
    from sophist.event_bus import Topics
    skip_events: list = []

    async def collect():
        async for ev in pipeline.bus.subscribe(topics={Topics.LLM_CALL_SKIPPED}):
            skip_events.append(ev.payload)
            if len(skip_events) >= 1:
                return

    collector = asyncio.create_task(collect())
    await asyncio.sleep(0)  # let the collector subscribe

    t1 = asyncio.create_task(pipeline.handle_utterance(_u("first")))
    await asyncio.sleep(0)
    await pipeline.handle_utterance(_u("second"))  # skipped, fires event

    await asyncio.wait_for(collector, timeout=1.0)
    release.set()
    await t1

    assert len(skip_events) == 1
    assert skip_events[0]["reason"] == "overloaded"


async def test_rate_limit_still_fires_when_under_concurrency_cap(tmp_path):
    """A burst that exhausts the per-minute budget should still emit
    reason='rate_limited' even though concurrency was never the issue."""
    clock = FakeClock()
    pipeline, mock = _make_pipeline(
        max_per_minute=2, max_concurrent=32, clock_fn=clock, tmp_path=tmp_path,
    )

    for i in range(5):
        await pipeline.handle_utterance(_u(f"utterance {i}"))
        clock.advance(0.1)

    assert mock.await_count == 2  # only the first two get through the rate limiter


# ---- Same-speaker cool-down tests ----
# Long-monologue fix: don't redundantly analyze every fragment from the
# same speaker. Cool-down applies only within a window; speaker changes
# and high-confidence regex hits bypass it.

async def test_same_speaker_continuation_skipped_within_cooldown(tmp_path):
    """Two utterances from the same speaker 5s apart with a 15s cool-down:
    only the first should reach the LLM."""
    clock = FakeClock()
    pipeline, mock = _make_pipeline(
        max_per_minute=100, cooldown=15.0, clock_fn=clock, tmp_path=tmp_path,
    )

    await pipeline.handle_utterance(_u("first thought", speaker="Speaker_A"))
    clock.advance(5.0)
    await pipeline.handle_utterance(_u("continuing the thought", speaker="Speaker_A"))

    assert mock.await_count == 1, "Same-speaker continuation should be skipped"


async def test_speaker_change_bypasses_cooldown(tmp_path):
    """When the speaker changes, the LLM fires regardless of how recently
    other speakers were analyzed."""
    clock = FakeClock()
    pipeline, mock = _make_pipeline(
        max_per_minute=100, cooldown=15.0, clock_fn=clock, tmp_path=tmp_path,
    )

    await pipeline.handle_utterance(_u("alice speaking", speaker="Speaker_A"))
    clock.advance(2.0)
    await pipeline.handle_utterance(_u("bob responds", speaker="Speaker_B"))
    clock.advance(2.0)
    await pipeline.handle_utterance(_u("alice replies", speaker="Speaker_A"))

    # First two fire (different speakers); third is alice within cooldown — skipped.
    assert mock.await_count == 2


async def test_cooldown_elapses_allows_reanalysis(tmp_path):
    """After the cool-down window passes, the same speaker is re-analyzed."""
    clock = FakeClock()
    pipeline, mock = _make_pipeline(
        max_per_minute=100, cooldown=15.0, clock_fn=clock, tmp_path=tmp_path,
    )

    await pipeline.handle_utterance(_u("first", speaker="Speaker_A"))
    clock.advance(5.0)
    await pipeline.handle_utterance(_u("continuation", speaker="Speaker_A"))
    clock.advance(20.0)  # well past 15s cool-down
    await pipeline.handle_utterance(_u("fresh thought", speaker="Speaker_A"))

    assert mock.await_count == 2  # first and third; middle skipped


async def test_high_confidence_regex_bypasses_cooldown(tmp_path):
    """A clear high-confidence fallacy mid-monologue should NOT be dropped —
    we never want to miss e.g. an obvious slippery-slope."""
    clock = FakeClock()
    pipeline, mock = _make_pipeline(
        max_per_minute=100, cooldown=15.0, clock_fn=clock, tmp_path=tmp_path,
    )

    # First utterance: normal, fires LLM.
    await pipeline.handle_utterance(_u("So I was saying the other day,", speaker="Speaker_A"))
    clock.advance(2.0)
    # Slippery slope is a HIGH-confidence pattern in core.yaml. Bypass cool-down.
    await pipeline.handle_utterance(
        _u("if we allow this, next thing you know they'll ban everything.", speaker="Speaker_A")
    )

    assert mock.await_count == 2


async def test_cooldown_zero_disables_feature(tmp_path):
    """cooldown=0 reverts to the previous always-analyze behavior."""
    clock = FakeClock()
    pipeline, mock = _make_pipeline(
        max_per_minute=100, cooldown=0.0, clock_fn=clock, tmp_path=tmp_path,
    )

    for i in range(5):
        await pipeline.handle_utterance(_u(f"line {i}", speaker="Speaker_A"))
        clock.advance(0.5)

    assert mock.await_count == 5


# ---- Force-analyze tests ----
# The manual ⚡ button on the UI calls pipeline.handle_utterance(force=True).
# It must bypass cool-down + rate-limit but still respect concurrency.

async def test_force_bypasses_continuation_cooldown(tmp_path):
    """A same-speaker continuation that would normally be skipped must
    reach the LLM when force=True."""
    clock = FakeClock()
    pipeline, mock = _make_pipeline(
        max_per_minute=100, cooldown=15.0, clock_fn=clock, tmp_path=tmp_path,
    )

    await pipeline.handle_utterance(_u("first", speaker="Speaker_A"))
    clock.advance(2.0)  # well within the cool-down window
    await pipeline.handle_utterance(_u("continuation", speaker="Speaker_A"), force=True)

    assert mock.await_count == 2  # both fired; force bypassed the cool-down


async def test_force_bypasses_rate_limit(tmp_path):
    """Once the per-minute budget is exhausted, normal calls are skipped
    but force=True still gets through."""
    clock = FakeClock()
    pipeline, mock = _make_pipeline(
        max_per_minute=1, cooldown=0, clock_fn=clock, tmp_path=tmp_path,
    )

    await pipeline.handle_utterance(_u("first", speaker="Speaker_A"))
    clock.advance(0.1)
    await pipeline.handle_utterance(_u("normal second", speaker="Speaker_B"))  # rate-limited
    clock.advance(0.1)
    await pipeline.handle_utterance(_u("forced third", speaker="Speaker_C"), force=True)

    assert mock.await_count == 2  # first + forced third; the normal second was skipped


async def test_force_still_respects_concurrency_cap(tmp_path):
    """force=True must NOT bypass the concurrency cap — a spammy click
    storm should not flood Ollama past its timeout window."""
    clock = FakeClock()
    release = asyncio.Event()

    async def slow_llm(target, **_):
        await release.wait()
        return AnalysisResult(utterance_id=target.id)

    pipeline, mock = _make_pipeline(
        max_per_minute=100,
        max_concurrent=1,
        clock_fn=clock,
        tmp_path=tmp_path,
        llm_side_effect=slow_llm,
    )

    # Fire one normal call to occupy the only concurrency slot.
    t1 = asyncio.create_task(pipeline.handle_utterance(_u("blocking call")))
    await asyncio.sleep(0)  # let t1 enter the LLM call

    # Force a second call. Concurrency is full, so it should be skipped
    # with reason=overloaded — NOT pushed through.
    await pipeline.handle_utterance(_u("forced"), force=True)
    assert mock.await_count == 1, "force=True should still respect concurrency cap"

    release.set()
    await t1


async def test_continuation_skip_publishes_reason(tmp_path):
    """The skip event should report reason='continuation' so the dev console
    can distinguish it from overloaded / rate_limited."""
    clock = FakeClock()
    pipeline, _mock = _make_pipeline(
        max_per_minute=100, cooldown=15.0, clock_fn=clock, tmp_path=tmp_path,
    )

    from sophist.event_bus import Topics
    skip_events: list = []

    async def collect():
        async for ev in pipeline.bus.subscribe(topics={Topics.LLM_CALL_SKIPPED}):
            skip_events.append(ev.payload)
            if len(skip_events) >= 1:
                return

    collector = asyncio.create_task(collect())
    await asyncio.sleep(0)

    await pipeline.handle_utterance(_u("first", speaker="Speaker_A"))
    clock.advance(2.0)
    await pipeline.handle_utterance(_u("continuation", speaker="Speaker_A"))

    await asyncio.wait_for(collector, timeout=1.0)
    assert skip_events[0]["reason"] == "continuation"
