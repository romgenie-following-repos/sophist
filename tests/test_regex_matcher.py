"""Tests for the regex fallacy matcher."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from sophist.analysis.regex_matcher import RegexMatcher
from sophist.analysis.types import Confidence, Utterance

BUILTIN = Path(__file__).resolve().parents[1] / "src" / "sophist" / "patterns" / "core.yaml"


def _u(text: str) -> Utterance:
    return Utterance(id=uuid4(), speaker_label="Speaker_A", display_name="", text=text)


def test_ad_hominem_detected_at_medium():
    m = RegexMatcher.from_files(BUILTIN)
    hits = m.scan(_u("You're just a contrarian."), Confidence.MEDIUM)
    assert any(h.fallacy_id == "ad_hominem" for h in hits)


def test_slippery_slope_detected_at_high():
    m = RegexMatcher.from_files(BUILTIN)
    hits = m.scan(
        _u("If we allow this, next thing you know they'll ban everything."),
        Confidence.HIGH,
    )
    assert any(h.fallacy_id == "slippery_slope" for h in hits)


def test_neutral_text_yields_nothing():
    m = RegexMatcher.from_files(BUILTIN)
    hits = m.scan(_u("I think we should consider the data carefully."), Confidence.MEDIUM)
    assert hits == []


def test_low_confidence_matches_are_candidates_without_high_confidence_hits():
    matcher = RegexMatcher.from_files(BUILTIN)
    utterance = _u("Obviously everyone knows this.")

    assert {"begging_the_question", "appeal_to_popularity"} <= set(
        matcher.candidate_ids(utterance)
    )
    high_confidence_ids = {
        hit.fallacy_id for hit in matcher.scan(utterance, Confidence.HIGH)
    }
    assert "begging_the_question" not in high_confidence_ids
