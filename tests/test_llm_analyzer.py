"""Tests for LLM response parsing — metadata extraction and normalization."""

from __future__ import annotations

import json
from uuid import uuid4

from sophist.analysis.llm_analyzer import _parse_result
from sophist.analysis.types import Utterance


def _u() -> Utterance:
    return Utterance(id=uuid4(), text="test")


def test_parse_full_metadata():
    target = _u()
    response = json.dumps(
        {
            "tone": "assertive",
            "sincerity": "high",
            "confidence": "high",
            "stance": "disagreeing",
            "heat": 1,
            "claim_type": "opinion",
            "bs_meter": "high",
            "bs_meter_reason": "claimed without evidence",
            "fallacies": [],
            "counter": None,
            "talking_point": None,
            "concession": None,
        }
    )
    result = _parse_result(response, target)
    assert result.metadata is not None
    m = result.metadata
    assert m.tone == "assertive"
    assert m.sincerity == "high"
    assert m.confidence == "high"
    assert m.stance == "disagreeing"
    assert m.heat == 1
    assert m.claim_type == "opinion"
    assert m.bs_meter == "high"
    assert m.bs_meter_reason == "claimed without evidence"


def test_parse_off_vocabulary_values_normalize_to_none():
    target = _u()
    response = json.dumps(
        {
            "tone": "snarky",          # not in vocabulary
            "sincerity": "definitely",  # not low/medium/high
            "confidence": "high",
            "stance": None,
            "heat": 99,                 # out of 0-3
            "claim_type": "factual",
            "bs_meter": "low",         # only medium/high accepted
            "fallacies": [],
        }
    )
    result = _parse_result(response, target)
    assert result.metadata is not None
    m = result.metadata
    assert m.tone is None
    assert m.sincerity is None
    assert m.confidence == "high"
    assert m.stance is None
    assert m.heat is None
    assert m.claim_type == "factual"
    assert m.bs_meter is None


def test_parse_missing_metadata_returns_none():
    """Legacy responses without any metadata keys should yield metadata=None
    rather than an UtteranceMetadata full of Nones."""
    target = _u()
    response = json.dumps(
        {
            "fallacies": [],
            "counter": None,
            "talking_point": None,
            "concession": None,
        }
    )
    result = _parse_result(response, target)
    assert result.metadata is None


def test_parse_accepts_stringified_heat():
    """qwen2.5 occasionally returns heat as a stringified int despite the
    schema. Accept it; reject non-digit strings and out-of-range values."""
    target = _u()
    response = json.dumps({"heat": "2", "tone": "neutral", "fallacies": []})
    result = _parse_result(response, target)
    assert result.metadata is not None
    assert result.metadata.heat == 2

    # Out-of-range stringified value normalizes to None.
    response = json.dumps({"heat": "9", "tone": "neutral", "fallacies": []})
    result = _parse_result(response, target)
    assert result.metadata is not None
    assert result.metadata.heat is None

    # Non-digit string normalizes to None.
    response = json.dumps({"heat": "high", "tone": "neutral", "fallacies": []})
    result = _parse_result(response, target)
    assert result.metadata is not None
    assert result.metadata.heat is None

    # Booleans are NOT accepted (Python `True` is technically an int).
    response = json.dumps({"heat": True, "tone": "neutral", "fallacies": []})
    result = _parse_result(response, target)
    assert result.metadata is not None
    assert result.metadata.heat is None


def test_parse_drops_dangling_bs_reason():
    """A bs_meter_reason without a valid bs_meter value should be dropped —
    the reason hover would otherwise lie about why an indicator isn't shown."""
    target = _u()
    response = json.dumps(
        {
            "bs_meter": None,
            "bs_meter_reason": "stale reason from previous attempt",
            "tone": "neutral",
            "fallacies": [],
        }
    )
    result = _parse_result(response, target)
    assert result.metadata is not None
    assert result.metadata.bs_meter is None
    assert result.metadata.bs_meter_reason is None


def test_parse_recovers_from_truncated_json():
    """When the LLM runs out of token budget mid-value, the parser should
    recover the complete fields above the truncation rather than dropping
    the whole response."""
    target = _u()
    # Realistic truncation: bs_meter_reason quote cut off mid-string. This
    # is the exact shape qwen2.5:14b produces when num_predict is exhausted.
    truncated = (
        '{\n'
        '    "tone": "assertive",\n'
        '    "sincerity": "high",\n'
        '    "confidence": "high",\n'
        '    "stance": "disagreeing",\n'
        '    "heat": 2,\n'
        '    "claim_type": "opinion",\n'
        '    "bs_meter": "high",\n'
        '    "bs_meter_reason": "Everyone knows immigr'
    )
    result = _parse_result(truncated, target)
    assert result.metadata is not None
    m = result.metadata
    # Fields above the truncation are recovered.
    assert m.tone == "assertive"
    assert m.sincerity == "high"
    assert m.confidence == "high"
    assert m.stance == "disagreeing"
    assert m.heat == 2
    assert m.claim_type == "opinion"
    assert m.bs_meter == "high"
    # bs_meter_reason was truncated and dropped; bs_meter survives but the
    # dangling-reason guard keeps the reason as None, not garbage.
    assert m.bs_meter_reason is None


def test_parse_unrepairable_truncation_returns_empty():
    """If repair can't produce valid JSON either, return an empty result —
    don't crash."""
    target = _u()
    # No top-level comma to slice on: nothing recoverable.
    response = '{"tone": "assertive"'
    result = _parse_result(response, target)
    # Empty result, no exception.
    assert result.metadata is None
    assert result.fallacies == ()


def test_parse_polygraph_round_trip():
    """polygraph 0/1/2/3 all survive parsing as ints."""
    target = _u()
    for level in (0, 1, 2, 3):
        response = json.dumps({"polygraph": level, "tone": "neutral", "fallacies": []})
        result = _parse_result(response, target)
        assert result.metadata is not None
        assert result.metadata.polygraph == level


def test_parse_polygraph_rejects_out_of_range():
    """Out-of-range, wrong type, or vocabulary-string polygraph → None."""
    target = _u()
    for bad in (5, -1, True, "high", None):
        response = json.dumps({"polygraph": bad, "tone": "neutral", "fallacies": []})
        result = _parse_result(response, target)
        assert result.metadata is not None
        assert result.metadata.polygraph is None, f"expected None for {bad!r}"


def test_parse_accepts_stringified_polygraph():
    """qwen sometimes returns ordinals as strings — accept "2", reject "9" / "x"."""
    target = _u()
    response = json.dumps({"polygraph": "2", "tone": "neutral", "fallacies": []})
    result = _parse_result(response, target)
    assert result.metadata is not None
    assert result.metadata.polygraph == 2

    response = json.dumps({"polygraph": "9", "tone": "neutral", "fallacies": []})
    result = _parse_result(response, target)
    assert result.metadata is not None
    assert result.metadata.polygraph is None

    response = json.dumps({"polygraph": "high", "tone": "neutral", "fallacies": []})
    result = _parse_result(response, target)
    assert result.metadata is not None
    assert result.metadata.polygraph is None


def test_parse_drops_polygraph_reason_below_threshold():
    """polygraph_reason only matters at level >= 2 — the chip doesn't surface
    below that, so a dangling reason would mislead any tooltip fallback."""
    target = _u()
    # Level 1 with a reason — reason should be dropped.
    response = json.dumps(
        {
            "polygraph": 1,
            "polygraph_reason": "stale reason from a prior pass",
            "tone": "neutral",
            "fallacies": [],
        }
    )
    result = _parse_result(response, target)
    assert result.metadata is not None
    assert result.metadata.polygraph == 1
    assert result.metadata.polygraph_reason is None

    # Level 2 with a reason — preserved.
    response = json.dumps(
        {
            "polygraph": 2,
            "polygraph_reason": "exactly 47%",
            "tone": "neutral",
            "fallacies": [],
        }
    )
    result = _parse_result(response, target)
    assert result.metadata is not None
    assert result.metadata.polygraph == 2
    assert result.metadata.polygraph_reason == "exactly 47%"


def test_parse_legacy_response_without_polygraph():
    """A pre-polygraph LLM response should still parse cleanly — both new
    fields default to None and don't break the rest of the metadata."""
    target = _u()
    response = json.dumps(
        {
            "tone": "assertive",
            "heat": 1,
            "bs_meter": "medium",
            "bs_meter_reason": "everyone agrees",
            "fallacies": [],
        }
    )
    result = _parse_result(response, target)
    assert result.metadata is not None
    assert result.metadata.tone == "assertive"
    assert result.metadata.heat == 1
    assert result.metadata.bs_meter == "medium"
    assert result.metadata.polygraph is None
    assert result.metadata.polygraph_reason is None


def test_parse_keeps_fallacies_with_metadata():
    """Metadata shouldn't break the existing fallacy parsing path."""
    target = _u()
    response = json.dumps(
        {
            "tone": "assertive",
            "stance": "disagreeing",
            "fallacies": [
                {
                    "fallacy_id": "appeal_to_popularity",
                    "quote": "everyone agrees",
                    "explanation": "claim that broad consensus implies truth",
                }
            ],
            "counter": "Consensus is not evidence.",
            "talking_point": None,
            "concession": None,
        }
    )
    result = _parse_result(response, target)
    assert result.metadata is not None
    assert result.metadata.tone == "assertive"
    assert len(result.fallacies) == 1
    assert result.fallacies[0].fallacy_id == "appeal_to_popularity"
    assert result.counter is not None
    assert result.counter.text == "Consensus is not evidence."
