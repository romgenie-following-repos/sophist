"""Check the mixed types delivered in a nested WebSocket payload."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import UUID

from sophist.server.routes_ws import _serialize


def test_nested_event_payload_preserves_numbers_and_encodes_typed_values():
    utterance_id = UUID(int=1)
    finished_at = datetime(2026, 5, 14, 21, 10, 47, tzinfo=timezone.utc)
    payload = {
        "utterance_id": utterance_id,
        "status": "finished",
        "details": {"duration_s": 2.738, "tokens_out": 187, "finished_at": finished_at},
        "chunks": [(utterance_id, 1.5, "sample", None)],
    }

    result = _serialize(payload)

    assert result == {
        "utterance_id": str(utterance_id),
        "status": "finished",
        "details": {
            "duration_s": 2.738,
            "tokens_out": 187,
            "finished_at": "2026-05-14T21:10:47+00:00",
        },
        "chunks": [[str(utterance_id), 1.5, "sample", None]],
    }
    assert type(result["details"]["duration_s"]) is float
    assert type(result["details"]["tokens_out"]) is int
    assert type(result["chunks"][0][1]) is float
