"""Tests for the persona prompt builder."""

from __future__ import annotations

import re
from datetime import datetime
from uuid import uuid4

from sophist.analysis.types import Utterance
from sophist.persona.prompt_builder import build_system_prompt, build_user_prompt


def test_prompt_schemas_preserve_metadata_and_neutral_limits():
    neutral = build_system_prompt("  ")
    active = build_system_prompt("Offer concrete evidence.")
    assert "neutral mode" in neutral.lower()
    assert "only the 'fallacies' field" in neutral

    schemas = []
    for prompt in (neutral, active):
        _, heading, schema = prompt.partition("OUTPUT SCHEMA:")
        assert heading
        fields = dict(re.findall(r'^ *"(\w+)": *(.*)$', schema, re.MULTILINE))
        assert {"fallacies", "fallacy_id"} <= fields.keys()
        schemas.append(fields)

    neutral_fields, active_fields = schemas
    metadata = (
        "tone", "sincerity", "confidence", "stance", "heat", "claim_type",
        "bs_meter", "bs_meter_reason", "polygraph", "polygraph_reason",
    )
    for field in metadata:
        assert neutral_fields[field] == active_fields[field]

    vocabulary = {
        "tone": "neutral assertive defensive dismissive sarcastic curious frustrated "
                "joking earnest hedging aggressive",
        "stance": "agreeing disagreeing qualifying pivoting asking joking narrating",
        "claim_type": "factual opinion anecdote question joke meta",
    }
    for field, expected in vocabulary.items():
        options = active_fields[field].strip('",<> ').split(" | ")
        assert set(expected.split()) <= set(options)

    for field in ("counter", "talking_point", "concession"):
        assert neutral_fields[field].removesuffix(",") == "null"
        assert active_fields[field].startswith('"string or null')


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
