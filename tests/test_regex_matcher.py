"""Tests for the regex fallacy matcher."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from sophist.analysis.regex_matcher import RegexMatcher
from sophist.analysis.types import Confidence, Utterance

BUILTIN = Path(__file__).resolve().parents[1] / "src" / "sophist" / "patterns" / "core.yaml"


def _u(text: str) -> Utterance:
    return Utterance(id=uuid4(), speaker_label="Speaker_A", display_name="", text=text)


def test_loads_builtin_patterns():
    m = RegexMatcher.from_files(BUILTIN)
    # at least a dozen patterns should be present
    assert m._rules  # noqa: SLF001
    assert "ad_hominem" in m._rules  # noqa: SLF001
    assert "slippery_slope" in m._rules  # noqa: SLF001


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


def test_low_confidence_filtered_when_threshold_high():
    m = RegexMatcher.from_files(BUILTIN)
    # "obviously" is a low-confidence begging_the_question marker
    hits = m.scan(_u("This is obviously wrong."), Confidence.HIGH)
    assert not any(h.fallacy_id == "begging_the_question" for h in hits)


def test_neutral_text_yields_nothing():
    m = RegexMatcher.from_files(BUILTIN)
    hits = m.scan(_u("I think we should consider the data carefully."), Confidence.MEDIUM)
    assert hits == []


def test_candidate_ids_returns_all_matches_regardless_of_confidence():
    m = RegexMatcher.from_files(BUILTIN)
    ids = m.candidate_ids(_u("Obviously everyone knows this."))
    # "obviously" → begging_the_question (low), "everyone knows" → appeal_to_popularity (medium)
    assert "begging_the_question" in ids
    assert "appeal_to_popularity" in ids
