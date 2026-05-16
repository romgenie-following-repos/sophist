"""Persona system: user-configurable viewpoint + behavior-layer scaffolding."""

from .prompt_builder import build_system_prompt, build_user_prompt
from .store import PersonaSnapshot, PersonaStore

__all__ = [
    "PersonaSnapshot",
    "PersonaStore",
    "build_system_prompt",
    "build_user_prompt",
]
