"""Server-side ring buffer of recent LLM calls for the dev console.

The pipeline publishes start/finished/skipped events on the event bus. This
module collects those events into a per-utterance record and stores the
full prompt + response text so the dev console's "view full prompt" modal
can fetch them via `/api/llm/calls/{utterance_id}`.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from typing import Any


class LLMCallLog:
    """Bounded LRU of recent LLM calls keyed by utterance_id.

    Each entry contains the snapshot timestamps, prompts, response, and
    a status ("pending" | "finished" | "skipped" | "error").
    """

    def __init__(self, maxlen: int = 200) -> None:
        self._items: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._maxlen = maxlen

    def _evict(self) -> None:
        while len(self._items) > self._maxlen:
            self._items.popitem(last=False)

    def started(
        self,
        utterance_id: str,
        *,
        speaker: str,
        text: str,
        system_prompt: str,
        user_prompt: str,
        candidates: list[str],
        budget_used: int,
        budget_max: int,
    ) -> None:
        self._items[utterance_id] = {
            "utterance_id": utterance_id,
            "speaker": speaker,
            "text": text,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "candidates": list(candidates),
            "started_at": time.time(),
            "finished_at": None,
            "duration_s": None,
            "response_raw": None,
            "tokens_out": None,
            "budget_used": budget_used,
            "budget_max": budget_max,
            "status": "pending",
            "skip_reason": None,
        }
        self._items.move_to_end(utterance_id)
        self._evict()

    def finished(
        self,
        utterance_id: str,
        *,
        response_raw: str,
        tokens_out: int | None,
        duration_s: float,
    ) -> None:
        entry = self._items.get(utterance_id)
        if entry is None:
            return
        entry["finished_at"] = time.time()
        entry["duration_s"] = duration_s
        entry["response_raw"] = response_raw
        entry["tokens_out"] = tokens_out
        entry["status"] = "finished"
        self._items.move_to_end(utterance_id)

    def skipped(
        self,
        utterance_id: str,
        *,
        speaker: str,
        text: str,
        reason: str,
        budget_used: int,
        budget_max: int,
    ) -> None:
        self._items[utterance_id] = {
            "utterance_id": utterance_id,
            "speaker": speaker,
            "text": text,
            "system_prompt": None,
            "user_prompt": None,
            "candidates": [],
            "started_at": time.time(),
            "finished_at": time.time(),
            "duration_s": 0,
            "response_raw": None,
            "tokens_out": None,
            "budget_used": budget_used,
            "budget_max": budget_max,
            "status": "skipped",
            "skip_reason": reason,
        }
        self._items.move_to_end(utterance_id)
        self._evict()

    def error(self, utterance_id: str, *, error: str) -> None:
        entry = self._items.get(utterance_id)
        if entry is None:
            return
        entry["status"] = "error"
        entry["skip_reason"] = error

    def list_recent(self, limit: int = 50) -> list[dict[str, Any]]:
        """Newest first. Strips the full prompts/response for list view."""
        items = list(self._items.values())[-limit:][::-1]
        return [
            {
                "utterance_id": e["utterance_id"],
                "speaker": e["speaker"],
                "text": e["text"],
                "candidates": e["candidates"],
                "started_at": e["started_at"],
                "duration_s": e["duration_s"],
                "tokens_out": e["tokens_out"],
                "budget_used": e["budget_used"],
                "budget_max": e["budget_max"],
                "status": e["status"],
                "skip_reason": e["skip_reason"],
            }
            for e in items
        ]

    def get(self, utterance_id: str) -> dict[str, Any] | None:
        return self._items.get(utterance_id)
