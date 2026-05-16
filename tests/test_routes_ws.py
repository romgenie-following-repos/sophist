"""Tests for the WebSocket payload serializer.

This pins down the float-vs-UUID bug: `float.hex()` exists in Python, so a
duck-typed `hasattr(obj, "hex")` check accidentally stringifies every float
in the outgoing payload — breaking client code like `duration_s.toFixed(2)`.
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID, uuid4

from sophist.server.routes_ws import _serialize


def test_uuid_becomes_string():
    uid = uuid4()
    assert _serialize(uid) == str(uid)


def test_float_passes_through_as_number():
    """The regression that crashed the dev-console LLM tab."""
    assert _serialize(4.123) == 4.123
    assert isinstance(_serialize(4.123), float)


def test_int_passes_through():
    assert _serialize(42) == 42
    assert isinstance(_serialize(42), int)


def test_string_passes_through():
    assert _serialize("hello") == "hello"


def test_none_passes_through():
    assert _serialize(None) is None


def test_dict_recursively_serialized():
    uid = uuid4()
    payload = {"id": uid, "duration_s": 4.123, "speaker": "Alice"}
    out = _serialize(payload)
    assert out == {"id": str(uid), "duration_s": 4.123, "speaker": "Alice"}
    assert isinstance(out["duration_s"], float), "floats must stay numeric"


def test_list_recursively_serialized():
    uid = uuid4()
    out = _serialize([uid, 1.5, "x"])
    assert out == [str(uid), 1.5, "x"]


def test_datetime_isoformat():
    dt = datetime(2026, 5, 14, 21, 10, 47)
    assert _serialize(dt) == dt.isoformat()


def test_nested_payload_like_llm_finished():
    """Shape of the real Topics.LLM_CALL_FINISHED payload."""
    uid = uuid4()
    payload = {
        "utterance_id": str(uid),
        "status": "finished",
        "duration_s": round(2.7384, 3),
        "tokens_out": 187,
    }
    out = _serialize(payload)
    # The crucial assertion: duration_s must remain a number, not become "2.738".
    assert isinstance(out["duration_s"], float)
    assert out["duration_s"] == 2.738
