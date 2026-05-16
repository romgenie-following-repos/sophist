"""Speech-to-text via faster-whisper on CUDA (Windows-only)."""

from .base import Transcriber, TranscriptSegment
from .faster_whisper import FasterWhisperTranscriber

__all__ = ["FasterWhisperTranscriber", "Transcriber", "TranscriptSegment"]
