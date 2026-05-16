"""Shared dependency container passed through the application."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .config import Config
from .event_bus import EventBus
from .persona.store import PersonaStore

if TYPE_CHECKING:
    from .analysis.pipeline import AnalysisPipeline
    from .analysis.synthesizer import ConversationSynthesizer
    from .analysis.turn_aggregator import TurnAggregator
    from .capture.vad import VadSegmenter
    from .capture.windows import WasapiCapture
    from .diarization.embedder import SpeakerEmbedder
    from .diarization.pyannote import PyannoteDiarizer
    from .diarization.speaker_registry import SpeakerRegistry
    from .orchestrator import CaptureOrchestrator
    from .server.llm_log import LLMCallLog
    from .server.log_buffer import LogRingBuffer
    from .server.metrics import MetricsCollector
    from .transcription.faster_whisper import FasterWhisperTranscriber


@dataclass
class Context:
    config: Config
    bus: EventBus
    persona: PersonaStore
    capture_loopback: WasapiCapture | None = field(default=None, repr=False)
    capture_mic: WasapiCapture | None = field(default=None, repr=False)
    transcriber: FasterWhisperTranscriber | None = field(default=None, repr=False)
    diarizer: PyannoteDiarizer | None = field(default=None, repr=False)
    embedder: SpeakerEmbedder | None = field(default=None, repr=False)
    speaker_registry: SpeakerRegistry | None = field(default=None, repr=False)
    pipeline: AnalysisPipeline | None = field(default=None, repr=False)
    turn_aggregator: TurnAggregator | None = field(default=None, repr=False)
    synthesizer: ConversationSynthesizer | None = field(default=None, repr=False)
    vad_loopback: VadSegmenter | None = field(default=None, repr=False)
    vad_mic: VadSegmenter | None = field(default=None, repr=False)
    orchestrator: CaptureOrchestrator | None = field(default=None, repr=False)
    log_buffer: LogRingBuffer | None = field(default=None, repr=False)
    llm_log: LLMCallLog | None = field(default=None, repr=False)
    metrics: MetricsCollector | None = field(default=None, repr=False)

    @classmethod
    def create(cls, config: Config) -> Context:
        return cls(
            config=config,
            bus=EventBus(),
            persona=PersonaStore.from_config(config.persona),
        )
