"""Regex-based fallacy detector. The fast first-pass layer.

Loads patterns from core.yaml (built-in) and optionally a user file, merges
them, and provides a scan(utterance) -> list[FallacyHit] method.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import structlog
import yaml

from .types import Confidence, FallacyHit, Utterance

logger = structlog.get_logger(__name__)


@dataclass
class PatternRule:
    fallacy_id: str
    name: str
    description: str
    confidence: Confidence
    compiled: list[re.Pattern[str]]
    examples: list[str]


class RegexMatcher:
    def __init__(self, rules: dict[str, PatternRule]) -> None:
        self._rules = rules

    @classmethod
    def from_files(
        cls,
        builtin_path: Path,
        user_path: Path | None = None,
    ) -> RegexMatcher:
        rules = _load_rules_file(builtin_path)
        if user_path and user_path.exists():
            user_rules = _load_rules_file(user_path)
            for fid, rule in user_rules.items():
                if fid in rules:
                    logger.info("regex_matcher.override", fallacy_id=fid)
                rules[fid] = rule
        logger.info("regex_matcher.loaded", count=len(rules))
        return cls(rules)

    def scan(self, utterance: Utterance, min_confidence: Confidence) -> list[FallacyHit]:
        """Return all matching fallacies at or above the given confidence."""
        text = utterance.text
        hits: list[FallacyHit] = []
        threshold = _conf_rank(min_confidence)

        for rule in self._rules.values():
            if _conf_rank(rule.confidence) < threshold:
                continue
            for pat in rule.compiled:
                m = pat.search(text)
                if m:
                    hits.append(
                        FallacyHit(
                            utterance_id=utterance.id,
                            fallacy_id=rule.fallacy_id,
                            fallacy_name=rule.name,
                            quote=m.group(0),
                            explanation=rule.description,
                            confidence=rule.confidence,
                            source="regex",
                        )
                    )
                    break  # one match per rule per utterance
        return hits

    def candidate_ids(self, utterance: Utterance) -> list[str]:
        """Return all fallacy_ids that have ANY pattern match, ignoring confidence.

        Used to feed the LLM hints about what to check more carefully.
        """
        text = utterance.text
        out: list[str] = []
        for rule in self._rules.values():
            if any(p.search(text) for p in rule.compiled):
                out.append(rule.fallacy_id)
        return out


def _conf_rank(c: Confidence) -> int:
    return {Confidence.LOW: 0, Confidence.MEDIUM: 1, Confidence.HIGH: 2}[c]


def _load_rules_file(path: Path) -> dict[str, PatternRule]:
    with path.open("r") as f:
        raw = yaml.safe_load(f) or {}

    rules: dict[str, PatternRule] = {}
    for fid, body in raw.items():
        try:
            compiled = [re.compile(p, re.IGNORECASE) for p in body.get("patterns", [])]
        except re.error as e:
            logger.error("regex_matcher.bad_pattern", fallacy_id=fid, error=str(e))
            continue

        rules[fid] = PatternRule(
            fallacy_id=fid,
            name=body.get("name", fid),
            description=body.get("description", ""),
            confidence=Confidence(body.get("confidence", "medium")),
            compiled=compiled,
            examples=body.get("examples", []),
        )
    return rules
