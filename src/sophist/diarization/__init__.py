"""Speaker diarization via pyannote.audio on CUDA (Windows-only)."""

from .base import Diarizer, SpeakerSegment
from .pyannote import PyannoteDiarizer
from .speaker_registry import SpeakerRegistry

__all__ = ["Diarizer", "PyannoteDiarizer", "SpeakerRegistry", "SpeakerSegment"]
