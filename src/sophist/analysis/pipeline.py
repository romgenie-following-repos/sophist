"""Analysis pipeline: orchestrates regex + LLM, fuses results, publishes events."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import structlog

from ..config import AnalysisConfig
from ..event_bus import EventBus, Topics
from ..persona.store import PersonaStore
from .llm_analyzer import LLMAnalyzer
from .regex_matcher import RegexMatcher
from .types import (
    AnalysisResult,
    Concession,
    Confidence,
    CounterArgument,
    FallacyHit,
    TalkingPoint,
    Utterance,
    UtteranceMetadata,
)

if TYPE_CHECKING:
    from ..server.llm_log import LLMCallLog

logger = structlog.get_logger(__name__)

# Rolling window over which max_llm_calls_per_minute is enforced.
_RATE_WINDOW_SECONDS = 60.0


@dataclass
class AnalysisPipeline:
    config: AnalysisConfig
    bus: EventBus
    matcher: RegexMatcher
    llm: LLMAnalyzer
    persona: PersonaStore
    # Injectable monotonic clock — tests substitute a fake clock here.
    clock: Callable[[], float] = field(default=time.monotonic)
    # Dev-console call log (P5 §5e). Optional; the pipeline writes
    # rate-limited skips here so the LLM tab can show them.
    llm_log: "LLMCallLog | None" = field(default=None)
    # rolling context buffer of recent utterances
    _context: deque[Utterance] = field(default_factory=lambda: deque(maxlen=40))
    # Timestamps (monotonic seconds) of recent LLM call *starts*. The size
    # cap is generous — pruning happens in _check_llm_capacity.
    _llm_call_log: deque[float] = field(default_factory=lambda: deque(maxlen=512))
    # Number of LLM calls currently in flight (await self.llm.analyze in
    # progress). Distinct from the rolling rate-limit log: with Ollama
    # taking ~14s per call, the per-minute cap can fire 7+ calls before
    # any of them finish — they all pile up at Ollama's side. This counter
    # is the second wall: never let more than max_concurrent_llm_calls run.
    _inflight_llm: int = 0
    # Per-stable-label monotonic timestamp of the last LLM call. Drives the
    # same-speaker cool-down: during a long monologue we skip LLM on each
    # fragment, freeing budget for genuine topic shifts.
    _last_llm_per_speaker: dict[str, float] = field(default_factory=dict)

    async def handle_utterance(
        self,
        utterance: Utterance,
        *,
        force: bool = False,
    ) -> AnalysisResult:
        """Run analysis for one utterance.

        `force=True` is for user-initiated re-analysis (the manual ⚡
        button): bypasses the same-speaker cool-down and the per-minute
        rate limit but still respects the in-flight concurrency cap so
        a spammy click can't flood Ollama past its timeout window.
        """
        self._context.append(utterance)

        # 1. Regex pass — fast, free.
        min_conf = Confidence(self.config.min_confidence)
        direct_hits = self.matcher.scan(utterance, min_conf)
        candidates = self.matcher.candidate_ids(utterance)

        # 2. Always attempt the LLM, subject to:
        #    - same-speaker cool-down (skip continuation noise)
        #    - rolling per-minute rate (sparse-conversation budget)
        #    - hard concurrency cap (so calls don't pile up at Ollama)
        #    Low-confidence regex candidates (fact_claim, "obviously", etc.)
        #    reach the LLM as hints — this is §2b from docs/issues.md.
        llm_result: AnalysisResult | None = None
        if force:
            # User-initiated: skip cool-down + rate-limit. Concurrency cap
            # still applies — even on force, a stampede of clicks can't
            # queue past Ollama's 60s timeout window.
            if self._inflight_llm >= self.config.max_concurrent_llm_calls:
                skip_reason: str | None = "overloaded"
            else:
                skip_reason = None
        else:
            skip_reason = self._check_continuation(utterance, direct_hits)
            if skip_reason is None:
                skip_reason = self._check_llm_capacity()
        if skip_reason is None:
            self._record_llm_call(utterance)
            self._inflight_llm += 1
            context_lines = list(self._context)[-self.llm.config.context_window_lines:-1]
            logger.debug(
                "pipeline.llm_called",
                utterance_id=str(utterance.id),
                candidates=candidates,
                budget_used=len(self._llm_call_log),
                budget_max=self.config.max_llm_calls_per_minute,
                inflight=self._inflight_llm,
            )
            try:
                llm_result = await self.llm.analyze(
                    target=utterance,
                    context=context_lines,
                    regex_candidates=candidates,
                    persona=self.persona.active,
                )
            finally:
                self._inflight_llm -= 1
        else:
            uid = str(utterance.id)
            budget_used = len(self._llm_call_log)
            budget_max = self.config.max_llm_calls_per_minute
            logger.info(
                "pipeline.llm_skipped",
                utterance_id=uid,
                reason=skip_reason,
                budget_used=budget_used,
                budget_max=budget_max,
                inflight=self._inflight_llm,
                inflight_max=self.config.max_concurrent_llm_calls,
            )
            if self.llm_log is not None:
                self.llm_log.skipped(
                    utterance_id=uid,
                    speaker=utterance.display,
                    text=utterance.text,
                    reason=skip_reason,
                    budget_used=budget_used,
                    budget_max=budget_max,
                )
            await self.bus.publish(
                Topics.LLM_CALL_SKIPPED,
                {
                    "utterance_id": uid,
                    "speaker": utterance.display,
                    "text": utterance.text[:120],
                    "reason": skip_reason,
                    "budget_used": budget_used,
                    "budget_max": budget_max,
                },
            )

        # 3. Fuse: prefer LLM-elaborated hits when available, but keep
        #    high-confidence regex hits even if the LLM didn't return them.
        if not direct_hits and llm_result is None:
            # Nothing to report — no regex hits, LLM didn't run.
            return AnalysisResult(utterance_id=utterance.id)

        fused = _fuse(direct_hits, llm_result, fallback_id=utterance.id)

        await self._publish(fused)
        return fused

    def _check_llm_capacity(self) -> str | None:
        """Returns None if the call may proceed, else a skip reason string.

        Concurrency-cap check fires before the rate-limit check so that an
        Ollama backup (the actual cause of timeouts) gets its own log line
        distinct from genuine budget exhaustion.
        """
        if self._inflight_llm >= self.config.max_concurrent_llm_calls:
            return "overloaded"
        cutoff = self.clock() - _RATE_WINDOW_SECONDS
        # Evict expired entries from the left.
        while self._llm_call_log and self._llm_call_log[0] < cutoff:
            self._llm_call_log.popleft()
        if len(self._llm_call_log) >= self.config.max_llm_calls_per_minute:
            return "rate_limited"
        return None

    def _can_call_llm(self) -> bool:
        """Back-compat shim — True iff a call may proceed right now.

        Does NOT check the per-speaker cool-down (that needs the utterance),
        so existing capacity-only tests still see the rate-limit / concurrency
        semantics they expect.
        """
        return self._check_llm_capacity() is None

    def _check_continuation(
        self,
        utterance: Utterance,
        direct_hits: list[FallacyHit],
    ) -> str | None:
        """Return 'continuation' if this utterance should be skipped as a
        same-speaker monologue fragment, else None.

        High-confidence regex hits always bypass the cool-down — a clear
        fallacy mid-monologue is exactly what we don't want to lose. The
        cool-down only applies when the same speaker has been analyzed
        recently AND nothing obvious was flagged.
        """
        cooldown = self.config.same_speaker_cooldown_seconds
        if cooldown <= 0:
            return None
        if any(h.confidence == Confidence.HIGH for h in direct_hits):
            return None
        last = self._last_llm_per_speaker.get(utterance.speaker_label)
        if last is None:
            return None
        if self.clock() - last >= cooldown:
            return None
        return "continuation"

    def _record_llm_call(self, utterance: Utterance | None = None) -> None:
        """Stamp a call as in-flight. Counts toward the rolling budget AND
        per-speaker cool-down. utterance is optional for back-compat with
        old test callers."""
        now = self.clock()
        self._llm_call_log.append(now)
        if utterance is not None:
            self._last_llm_per_speaker[utterance.speaker_label] = now

    async def _publish(self, result: AnalysisResult) -> None:
        # Combined event for the web UI to render as a single card-update.
        await self.bus.publish(Topics.ANALYSIS_RESULT, _result_payload(result))

        # Granular events for any consumers that want them.
        for hit in result.fallacies:
            await self.bus.publish(Topics.ANALYSIS_FALLACY, _hit_payload(hit))
        if result.counter:
            await self.bus.publish(Topics.ANALYSIS_COUNTER, _counter_payload(result.counter))
        if result.talking_point:
            await self.bus.publish(Topics.ANALYSIS_TALKING_POINT, _tp_payload(result.talking_point))
        if result.concession:
            await self.bus.publish(Topics.ANALYSIS_CONCESSION, _conc_payload(result.concession))


def _fuse(
    direct: list[FallacyHit],
    llm: AnalysisResult | None,
    fallback_id: object | None = None,
) -> AnalysisResult:
    if llm is None:
        utterance_id = direct[0].utterance_id if direct else fallback_id
        return AnalysisResult(utterance_id=utterance_id, fallacies=tuple(direct))

    # Deduplicate by fallacy_id; LLM hits win for explanation quality.
    seen: dict[str, FallacyHit] = {h.fallacy_id: h for h in direct}
    for h in llm.fallacies:
        seen[h.fallacy_id] = h

    return AnalysisResult(
        utterance_id=llm.utterance_id,
        fallacies=tuple(seen.values()),
        counter=llm.counter,
        talking_point=llm.talking_point,
        concession=llm.concession,
        metadata=llm.metadata,
    )


def _hit_payload(h: FallacyHit) -> dict:
    return {
        "utterance_id": str(h.utterance_id),
        "fallacy_id": h.fallacy_id,
        "fallacy_name": h.fallacy_name,
        "quote": h.quote,
        "explanation": h.explanation,
        "confidence": h.confidence.value,
        "source": h.source,
    }


def _counter_payload(c: CounterArgument) -> dict:
    return {
        "utterance_id": str(c.utterance_id),
        "text": c.text,
        "targets_fallacy_id": c.targets_fallacy_id,
    }


def _tp_payload(t: TalkingPoint) -> dict:
    return {"utterance_id": str(t.utterance_id), "text": t.text}


def _conc_payload(c: Concession) -> dict:
    return {"utterance_id": str(c.utterance_id), "text": c.text}


def _metadata_payload(m: UtteranceMetadata) -> dict:
    return {
        "tone": m.tone,
        "sincerity": m.sincerity,
        "confidence": m.confidence,
        "stance": m.stance,
        "heat": m.heat,
        "claim_type": m.claim_type,
        "bs_meter": m.bs_meter,
        "bs_meter_reason": m.bs_meter_reason,
        "polygraph": m.polygraph,
        "polygraph_reason": m.polygraph_reason,
    }


def _result_payload(r: AnalysisResult) -> dict:
    return {
        "utterance_id": str(r.utterance_id),
        "fallacies": [_hit_payload(h) for h in r.fallacies],
        "counter": _counter_payload(r.counter) if r.counter else None,
        "talking_point": _tp_payload(r.talking_point) if r.talking_point else None,
        "concession": _conc_payload(r.concession) if r.concession else None,
        "metadata": _metadata_payload(r.metadata) if r.metadata else None,
    }
