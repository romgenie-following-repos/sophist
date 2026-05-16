"""LLM analyzer: calls Ollama with persona-wrapped prompts, parses JSON output."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import httpx
import structlog

from ..config import LLMConfig
from ..event_bus import EventBus, Topics
from ..persona import PersonaSnapshot, build_system_prompt, build_user_prompt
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
    from ..server.metrics import MetricsCollector

logger = structlog.get_logger(__name__)


@dataclass(slots=True)
class LLMAnalyzer:
    config: LLMConfig
    client: httpx.AsyncClient
    # Dev-console plumbing (P5 §5e/§5f). All optional; analyze() falls
    # back to the original code path when any is None.
    bus: EventBus | None = field(default=None)
    llm_log: "LLMCallLog | None" = field(default=None)
    metrics: "MetricsCollector | None" = field(default=None)

    async def analyze(
        self,
        target: Utterance,
        context: list[Utterance],
        regex_candidates: list[str],
        persona: PersonaSnapshot,
    ) -> AnalysisResult:
        system = build_system_prompt(persona.text, persona.strict_mode)
        user = build_user_prompt(target, context, regex_candidates)
        uid = str(target.id)

        # Approximate token count (~4 chars per token; close enough for UI display).
        tokens_in = (len(system) + len(user)) // 4

        # Record server-side first so the modal can fetch full prompts even
        # if the LLM call is still in flight.
        if self.llm_log is not None:
            self.llm_log.started(
                utterance_id=uid,
                speaker=target.display,
                text=target.text,
                system_prompt=system,
                user_prompt=user,
                candidates=list(regex_candidates),
                budget_used=0,  # populated by pipeline if known
                budget_max=0,
            )

        if self.bus is not None:
            await self.bus.publish(
                Topics.LLM_CALL_STARTED,
                {
                    "utterance_id": uid,
                    "speaker": target.display,
                    "text": target.text[:120],
                    "candidates": list(regex_candidates),
                    "tokens_in": tokens_in,
                },
            )

        body = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": self.config.temperature,
                "num_predict": self.config.max_tokens,
            },
        }

        t0 = time.monotonic()
        try:
            resp = await self.client.post(
                f"{self.config.endpoint}/api/chat",
                json=body,
                timeout=60.0,
            )
            resp.raise_for_status()
        except httpx.HTTPError as e:
            logger.error("llm.request_failed", error=str(e))
            duration = time.monotonic() - t0
            if self.llm_log is not None:
                self.llm_log.error(uid, error=str(e))
            if self.bus is not None:
                await self.bus.publish(
                    Topics.LLM_CALL_FINISHED,
                    {
                        "utterance_id": uid,
                        "status": "error",
                        "duration_s": round(duration, 3),
                        "error": str(e),
                    },
                )
            return AnalysisResult(utterance_id=target.id)

        duration = time.monotonic() - t0
        data = resp.json()
        content = data.get("message", {}).get("content", "")
        # Ollama returns eval_count for tokens generated.
        tokens_out = data.get("eval_count")

        if self.metrics is not None:
            self.metrics.stage("llm").record(duration)
            # Also surface tok/s on the stage info so the Pipeline tab can show it.
            if tokens_out and duration > 0:
                self.metrics.stage("llm").set_info(
                    last_tok_per_sec=round(tokens_out / duration, 1),
                    model=self.config.model,
                )

        if self.llm_log is not None:
            self.llm_log.finished(
                uid,
                response_raw=content,
                tokens_out=tokens_out,
                duration_s=duration,
            )
        if self.bus is not None:
            await self.bus.publish(
                Topics.LLM_CALL_FINISHED,
                {
                    "utterance_id": uid,
                    "status": "finished",
                    "duration_s": round(duration, 3),
                    "tokens_out": tokens_out,
                },
            )

        return _parse_result(content, target)

    async def generate_followup(
        self,
        fallacy_name: str,
        quote: str,
        persona: PersonaSnapshot,
    ) -> str:
        """One-shot helper: generate a short follow-up question that exposes
        a flagged fallacy. Used by the 'try angle' interactive button. Not
        gated by the rate limiter — it's user-initiated, low-frequency."""
        persona_text = persona.text.strip() or "(no specific viewpoint — be fair-minded)"
        user = (
            f"PERSONA: {persona_text}\n"
            f"FALLACY: {fallacy_name}\n"
            f'QUOTE: "{quote}"\n\n'
            "QUESTION:"
        )
        body = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": _FOLLOWUP_SYSTEM},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {
                "temperature": 0.5,
                "num_predict": 80,
            },
        }
        try:
            resp = await self.client.post(
                f"{self.config.endpoint}/api/chat",
                json=body,
                timeout=30.0,
            )
            resp.raise_for_status()
        except httpx.HTTPError as e:
            logger.error("llm.followup_failed", error=str(e))
            return ""
        data = resp.json()
        text = data.get("message", {}).get("content", "").strip()
        # Strip surrounding quotes / common preambles the model adds despite the prompt.
        text = text.strip('"\'')
        for prefix in ("Question:", "QUESTION:"):
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
        return text

    async def generate_synthesis(
        self,
        utterances: list[dict],
        persona: PersonaSnapshot,
    ) -> dict | None:
        """Summarize a recent stretch of conversation. Returns a dict with
        narrative / persona_state / next_move, or None on failure."""
        persona_text = persona.text.strip() or "(none — neutral observer)"
        lines = "\n".join(
            f"[{u.get('speaker', '?')}] {u.get('text', '')}"
            for u in utterances
        ) or "(no transcript)"
        user = (
            f"PERSONA: {persona_text}\n\n"
            f"RECENT TRANSCRIPT (oldest first):\n{lines}\n\n"
            "Respond with JSON only."
        )
        body = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": _SYNTHESIS_SYSTEM},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.4,
                "num_predict": 250,
            },
        }
        try:
            resp = await self.client.post(
                f"{self.config.endpoint}/api/chat",
                json=body,
                timeout=60.0,
            )
            resp.raise_for_status()
        except httpx.HTTPError as e:
            logger.error("llm.synthesis_failed", error=str(e))
            return None
        content = resp.json().get("message", {}).get("content", "")
        match = _JSON_BLOCK.search(content)
        if not match:
            # Try the truncation repair as a fallback.
            repaired = _repair_truncated_json(content)
            if repaired is None:
                logger.warning("llm.synthesis_no_json", content=content[:200])
                return None
            content = repaired
        else:
            content = match.group(0)
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as e:
            logger.warning("llm.synthesis_bad_json", error=str(e))
            return None
        # Normalize the persona_state to the closed vocabulary.
        ps = parsed.get("persona_state")
        if ps not in ("winning", "losing", "neutral", "n/a"):
            parsed["persona_state"] = "n/a"
        # next_move "null" or empty string → real None.
        nm = parsed.get("next_move")
        if isinstance(nm, str):
            nm_s = nm.strip()
            parsed["next_move"] = None if nm_s.lower() in ("", "null", "none") else nm_s
        else:
            parsed["next_move"] = None
        # narrative must be a non-empty string to be worth publishing.
        narrative = parsed.get("narrative")
        if not isinstance(narrative, str) or not narrative.strip():
            return None
        parsed["narrative"] = narrative.strip()
        return parsed


_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


_FOLLOWUP_SYSTEM = """You are Sophist. From the configured persona's viewpoint, \
generate ONE short question (a single sentence, under 25 words) that exposes \
the named fallacy when the speaker made the quoted claim. The question should \
be the kind of thing the user could say out loud in the conversation right now \
— direct, specific, conversational. Output just the question. No preamble, no \
quotes, no formatting."""


_SYNTHESIS_SYSTEM = """You are Sophist. Summarize a recent stretch of \
conversation for the user, who is arguing from the configured persona. Output \
valid JSON only, matching this schema:

{
  "narrative": "3-4 sentences. What's being discussed and who is pushing back \
on whom. Neutral and factual — not interpretive.",
  "persona_state": "<winning | losing | neutral | n/a>",
  "next_move": "<one sentence the user could say to advance their side, or \
null if there is no clear opening>"
}

persona_state rules:
- "winning" if the persona's view has been advanced effectively and not \
rebutted
- "losing" if the persona's view has been undermined and not defended
- "neutral" if contested without clear advantage
- "n/a" if no persona is configured

Be terse. No preamble. JSON only."""


def _repair_truncated_json(content: str) -> str | None:
    """Best-effort repair when an LLM response was cut off mid-value.

    Finds the rightmost top-level comma (depth 1, not inside a string), slices
    everything after it, and closes with `}`. Recovers complete fields while
    discarding the truncated tail. Returns None if no repair is possible.
    """
    last_comma = -1
    depth = 0
    in_string = False
    escape = False
    for i, c in enumerate(content):
        if escape:
            escape = False
            continue
        if c == "\\":
            escape = True
            continue
        if c == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
        elif c == "," and depth == 1:
            last_comma = i
    if last_comma < 0:
        return None
    return content[:last_comma] + "}"

# Closed vocabularies — must match the Literal types in analysis.types.
_TONES = frozenset(
    {
        "neutral",
        "assertive",
        "defensive",
        "dismissive",
        "sarcastic",
        "curious",
        "frustrated",
        "joking",
        "earnest",
        "hedging",
        "aggressive",
    }
)
_LEVELS = frozenset({"low", "medium", "high"})
_STANCES = frozenset(
    {"agreeing", "disagreeing", "qualifying", "pivoting", "asking", "joking", "narrating"}
)
_CLAIM_TYPES = frozenset({"factual", "opinion", "anecdote", "question", "joke", "meta"})
_BS_LEVELS = frozenset({"medium", "high"})
_METADATA_KEYS = (
    "tone",
    "sincerity",
    "confidence",
    "stance",
    "heat",
    "claim_type",
    "bs_meter",
    "bs_meter_reason",
    "polygraph",
    "polygraph_reason",
)


def _pick(val: object, allowed: frozenset[str]) -> str | None:
    """Return val iff it's a string in the allowed vocabulary, else None."""
    return val if isinstance(val, str) and val in allowed else None


def _parse_metadata(parsed: dict) -> UtteranceMetadata | None:
    """Extract the metadata block. Returns None if the model emitted none of
    the metadata keys (so legacy responses don't produce empty-but-present
    metadata). Off-vocabulary values normalize to None per-field."""
    if not any(k in parsed for k in _METADATA_KEYS):
        return None

    heat_raw = parsed.get("heat")
    # qwen sometimes returns heat as a stringified int ("0" vs 0). Accept both.
    if isinstance(heat_raw, bool):  # bool is a subclass of int — exclude.
        heat: int | None = None
    elif isinstance(heat_raw, int) and 0 <= heat_raw <= 3:
        heat = heat_raw
    elif isinstance(heat_raw, str) and heat_raw.isdigit() and 0 <= int(heat_raw) <= 3:
        heat = int(heat_raw)
    else:
        heat = None

    bs = _pick(parsed.get("bs_meter"), _BS_LEVELS)
    reason_raw = parsed.get("bs_meter_reason")
    # Reason is only meaningful when bs_meter fires; drop dangling reasons.
    bs_reason = (
        reason_raw.strip()
        if bs is not None and isinstance(reason_raw, str) and reason_raw.strip()
        else None
    )

    # Polygraph: same int 0-3 parsing as heat (bool excluded, stringified
    # ints accepted). qwen tends to under-use 3, llama tends to over-use 2 —
    # same drift pattern as heat.
    poly_raw = parsed.get("polygraph")
    if isinstance(poly_raw, bool):
        polygraph: int | None = None
    elif isinstance(poly_raw, int) and 0 <= poly_raw <= 3:
        polygraph = poly_raw
    elif isinstance(poly_raw, str) and poly_raw.isdigit() and 0 <= int(poly_raw) <= 3:
        polygraph = int(poly_raw)
    else:
        polygraph = None

    poly_reason_raw = parsed.get("polygraph_reason")
    # Levels 0/1 are ambient — no reason needed. Only preserve the reason
    # when the badge actually surfaces (>= 2), mirroring the bs_meter guard.
    poly_reason = (
        poly_reason_raw.strip()
        if polygraph is not None
        and polygraph >= 2
        and isinstance(poly_reason_raw, str)
        and poly_reason_raw.strip()
        else None
    )

    return UtteranceMetadata(
        tone=_pick(parsed.get("tone"), _TONES),
        sincerity=_pick(parsed.get("sincerity"), _LEVELS),
        confidence=_pick(parsed.get("confidence"), _LEVELS),
        stance=_pick(parsed.get("stance"), _STANCES),
        heat=heat,
        claim_type=_pick(parsed.get("claim_type"), _CLAIM_TYPES),
        bs_meter=bs,
        bs_meter_reason=bs_reason,
        polygraph=polygraph,
        polygraph_reason=poly_reason,
    )


def _parse_result(content: str, target: Utterance) -> AnalysisResult:
    """Parse the LLM's JSON output into structured types.

    The LLM is told to return JSON only, but we tolerate stray text by
    extracting the first {...} block.
    """
    match = _JSON_BLOCK.search(content)
    if match:
        raw = match.group(0)
    else:
        # No closing brace — the response was truncated before completing
        # the JSON object. Slice from the first `{` and let repair handle it.
        start = content.find("{")
        if start < 0:
            logger.warning("llm.no_json_found", content=content[:200])
            return AnalysisResult(utterance_id=target.id)
        raw = content[start:]

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as e:
        # Truncated response (token budget exhausted) — try to recover.
        repaired = _repair_truncated_json(raw)
        if repaired is None:
            logger.warning("llm.invalid_json", error=str(e), content=content[:200])
            return AnalysisResult(utterance_id=target.id)
        try:
            parsed = json.loads(repaired)
            logger.info("llm.json_repaired", recovered_bytes=len(repaired), original_bytes=len(raw))
        except json.JSONDecodeError as e2:
            logger.warning("llm.invalid_json", error=str(e2), content=content[:200])
            return AnalysisResult(utterance_id=target.id)

    fallacies: list[FallacyHit] = []
    for f in parsed.get("fallacies") or []:
        if not isinstance(f, dict):
            continue
        fid = f.get("fallacy_id") or "unknown"
        # The LLM sometimes emits `fallacy_id: "none"` (or "n/a", "null") as
        # a "no fallacy here" signal rather than just omitting the array
        # entry. Don't surface these as real tags.
        if fid.strip().lower() in {"none", "n/a", "null", "no_fallacy", "unknown"}:
            continue
        fallacies.append(
            FallacyHit(
                utterance_id=target.id,
                fallacy_id=fid,
                fallacy_name=fid.replace("_", " ").title(),
                quote=f.get("quote", ""),
                explanation=f.get("explanation", ""),
                confidence=Confidence.MEDIUM,
                source="llm",
            )
        )

    counter_text = parsed.get("counter")
    counter = (
        CounterArgument(utterance_id=target.id, text=counter_text)
        if isinstance(counter_text, str) and counter_text.strip()
        else None
    )

    tp_text = parsed.get("talking_point")
    talking_point = (
        TalkingPoint(utterance_id=target.id, text=tp_text)
        if isinstance(tp_text, str) and tp_text.strip()
        else None
    )

    conc_text = parsed.get("concession")
    concession = (
        Concession(utterance_id=target.id, text=conc_text)
        if isinstance(conc_text, str) and conc_text.strip()
        else None
    )

    return AnalysisResult(
        utterance_id=target.id,
        fallacies=tuple(fallacies),
        counter=counter,
        talking_point=talking_point,
        concession=concession,
        metadata=_parse_metadata(parsed),
    )
