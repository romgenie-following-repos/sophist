"""Persistence and live state for the configured persona.

In-memory current persona + on-disk history of saved personas so users can
switch between named viewpoints. Saving a persona is explicit (the user
clicks 'save'); the in-memory current value can be modified without saving.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Self

import yaml

from ..config import PersonaConfig


@dataclass(slots=True)
class PersonaSnapshot:
    text: str = ""
    strict_mode: bool = False
    name: str = ""  # optional user-given name when saved
    updated_at: datetime = field(default_factory=datetime.utcnow)


class PersonaStore:
    """Holds the active persona and a history of saved ones."""

    def __init__(
        self,
        active: PersonaSnapshot,
        history_path: Path,
        history: list[PersonaSnapshot] | None = None,
    ) -> None:
        self._active = active
        self._history_path = history_path
        self._history: list[PersonaSnapshot] = history or []

    @classmethod
    def from_config(cls, cfg: PersonaConfig) -> Self:
        path = Path(cfg.history_path)
        active = PersonaSnapshot(text=cfg.text, strict_mode=cfg.strict_mode)
        history: list[PersonaSnapshot] = []
        if path.exists():
            with path.open("r") as f:
                raw = yaml.safe_load(f) or []
                for item in raw:
                    history.append(
                        PersonaSnapshot(
                            text=item.get("text", ""),
                            strict_mode=item.get("strict_mode", False),
                            name=item.get("name", ""),
                            updated_at=datetime.fromisoformat(
                                item.get("updated_at", datetime.utcnow().isoformat())
                            ),
                        )
                    )
        return cls(active=active, history_path=path, history=history)

    @property
    def active(self) -> PersonaSnapshot:
        return self._active

    @property
    def history(self) -> list[PersonaSnapshot]:
        return list(self._history)

    def update_active(self, text: str | None = None, strict_mode: bool | None = None) -> PersonaSnapshot:
        if text is not None:
            self._active.text = text
        if strict_mode is not None:
            self._active.strict_mode = strict_mode
        self._active.updated_at = datetime.utcnow()
        return self._active

    def save(self, name: str) -> PersonaSnapshot:
        """Save the current active persona to history under `name`."""
        snapshot = PersonaSnapshot(
            text=self._active.text,
            strict_mode=self._active.strict_mode,
            name=name,
            updated_at=datetime.utcnow(),
        )
        # Replace any existing entry with the same name.
        self._history = [h for h in self._history if h.name != name]
        self._history.append(snapshot)
        self._persist()
        return snapshot

    def load(self, name: str) -> PersonaSnapshot | None:
        for h in self._history:
            if h.name == name:
                self._active = PersonaSnapshot(
                    text=h.text, strict_mode=h.strict_mode, updated_at=datetime.utcnow()
                )
                return self._active
        return None

    def _persist(self) -> None:
        self._history_path.parent.mkdir(parents=True, exist_ok=True)
        data = [
            {
                "name": h.name,
                "text": h.text,
                "strict_mode": h.strict_mode,
                "updated_at": h.updated_at.isoformat(),
            }
            for h in self._history
        ]
        with self._history_path.open("w") as f:
            yaml.safe_dump(data, f, sort_keys=False)
