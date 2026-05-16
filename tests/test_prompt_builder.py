"""Tests for the persona prompt builder."""

from __future__ import annotations

from datetime import datetime
from uuid import uuid4

from sophist.analysis.types import Utterance
from sophist.persona.prompt_builder import build_system_prompt, build_user_prompt


def test_blank_persona_triggers_neutral_mode():
    prompt = build_system_prompt("", strict_mode=False)
    assert "neutral mode" in prompt.lower()
    assert "only the 'fallacies' field" in prompt


def test_strict_mode_disables_concessions():
    prompt = build_system_prompt("argue from a conservative perspective", strict_mode=True)
    assert "debate-practice" in prompt.lower()
    assert "do not include concessions" in prompt.lower()


def test_non_strict_default_allows_concessions():
    prompt = build_system_prompt("argue from a conservative perspective", strict_mode=False)
    assert "concede obviously weak points" in prompt.lower()


def test_user_persona_text_appears_in_prompt():
    persona = "Argue from a libertarian perspective. Focus on liberty."
    prompt = build_system_prompt(persona, strict_mode=False)
    assert persona in prompt


def test_output_schema_in_prompt():
    prompt = build_system_prompt("", strict_mode=False)
    assert "fallacy_id" in prompt
    assert "OUTPUT SCHEMA" in prompt


def test_user_prompt_includes_target_and_context():
    target = Utterance(
        id=uuid4(),
        speaker_label="Speaker_A",
        display_name="Alice",
        text="Everyone knows this is wrong.",
        timestamp=datetime(2026, 5, 12, 14, 23, 35),
    )
    context = [
        Utterance(
            id=uuid4(),
            speaker_label="Speaker_B",
            display_name="Bob",
            text="I disagree.",
            timestamp=datetime(2026, 5, 12, 14, 23, 30),
        ),
    ]
    prompt = build_user_prompt(target, context, regex_candidates=["appeal_to_popularity"])
    assert "Alice" in prompt
    assert "Bob" in prompt
    assert "Everyone knows" in prompt
    assert "I disagree" in prompt
    assert "appeal_to_popularity" in prompt


def test_user_prompt_handles_empty_context():
    target = Utterance(text="Test")
    prompt = build_user_prompt(target, [], regex_candidates=[])
    assert "no prior context yet" in prompt
    assert "Regex pre-scan flagged: nothing" in prompt


def test_metadata_enum_values_in_schema():
    """Every enum value the parser accepts must appear in the schema string,
    otherwise the model has no way to pick the right token."""
    prompt = build_system_prompt("argue libertarianism", strict_mode=False)
    for tone in (
        "neutral", "assertive", "defensive", "dismissive", "sarcastic",
        "curious", "frustrated", "joking", "earnest", "hedging", "aggressive",
    ):
        assert tone in prompt, f"tone value missing: {tone}"
    for stance in (
        "agreeing", "disagreeing", "qualifying", "pivoting", "asking", "narrating",
    ):
        assert stance in prompt, f"stance value missing: {stance}"
    for claim in ("factual", "opinion", "anecdote", "question", "meta"):
        assert claim in prompt, f"claim_type value missing: {claim}"
    assert "bs_meter" in prompt
    assert "bs_meter_reason" in prompt
    assert "heat" in prompt


def test_neutral_mode_still_emits_metadata_fields():
    """Metadata is observational and must fire in both modes; only the
    argumentative trio is pinned to null in neutral mode."""
    prompt = build_system_prompt("", strict_mode=False)
    assert "tone" in prompt
    assert "bs_meter" in prompt
    # Existing substring still holds — argumentative output stays gated.
    assert "only the 'fallacies' field" in prompt


def test_polygraph_in_schema_both_modes():
    """Polygraph is observational and must appear in both schemas."""
    persona_prompt = build_system_prompt("argue libertarianism", strict_mode=False)
    neutral_prompt = build_system_prompt("", strict_mode=False)
    for prompt in (persona_prompt, neutral_prompt):
        assert "polygraph" in prompt
        assert "polygraph_reason" in prompt


def test_polygraph_calibration_anchors_in_prompt():
    """The level anchors are load-bearing — without them the LLM either
    over-fires on every 'I think' or never goes above 1. A refactor that
    silently strips this guidance should fail this test."""
    prompt = build_system_prompt("argue libertarianism", strict_mode=False)
    # Distinct from bs_meter — this matters for model calibration.
    assert "distinct from `bs_meter`" in prompt
    # Each level needs its concrete anchor present.
    assert "direct, committed speech" in prompt
    assert "natural caution" in prompt
    assert "clear evasion" in prompt
    assert "self-contradiction" in prompt
    # Anti-overfire rule on natural filler.
    assert "NOT fishy" in prompt
