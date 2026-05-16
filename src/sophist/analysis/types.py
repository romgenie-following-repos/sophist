"""Core analysis types shared across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Literal
from uuid import UUID, uuid4


class Confidence(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


# Fixed vocabularies for per-utterance metadata. The LLM picks from these
# verbatim or returns None; `_parse_result` normalizes anything off-list to
# None so a stray value can never propagate through the pipeline.
Tone = Literal[
    "neutral",
    "assertive",
    "defensive",
    "dismissive",
    "sarcastic",
    "curious",
    "frustrated",
    "joking",
    "earnest",
    "hedging",
    "aggressive",
]
Level = Literal["low", "medium", "high"]
Stance = Literal[
    "agreeing",
    "disagreeing",
    "qualifying",
    "pivoting",
    "asking",
    "joking",
    "narrating",
]
Heat = Literal[0, 1, 2, 3]
ClaimType = Literal["factual", "opinion", "anecdote", "question", "joke", "meta"]
BsLevel = Literal["medium", "high"]
# Polygraph: behavioral lying tells (hedging, evasion, self-contradiction,
# implausible specificity). Orthogonal to bs_meter — that scores factual
# fabrication, this scores how shifty the speaker *sounds*. Ordinal so the
# LLM can express progressive intensity, matching the `heat` style.
Polygraph = Literal[0, 1, 2, 3]


@dataclass(frozen=True, slots=True)
class Utterance:
    """A single transcribed chunk from one speaker."""

    id: UUID = field(default_factory=uuid4)
    speaker_label: str = "Speaker_A"  # diarization output, e.g. "Speaker_A"
    display_name: str = ""             # user-renamed, falls back to speaker_label
    text: str = ""
    timestamp: datetime = field(default_factory=datetime.utcnow)
    duration_seconds: float = 0.0
    # Which capture stream produced this utterance. "loopback" is the system
    # audio path (other parties through the user's speakers, diarized);
    # "mic" is the local user's microphone (single known speaker, skips
    # diarization). Defaults to "loopback" so existing call sites and tests
    # keep working unchanged.
    source: Literal["mic", "loopback"] = "loopback"

    @property
    def display(self) -> str:
        return self.display_name or self.speaker_label


@dataclass(frozen=True, slots=True)
class FallacyHit:
    utterance_id: UUID
    fallacy_id: str
    fallacy_name: str
    quote: str
    explanation: str
    confidence: Confidence
    source: Literal["regex", "llm", "hybrid"] = "regex"


@dataclass(frozen=True, slots=True)
class CounterArgument:
    utterance_id: UUID
    text: str
    targets_fallacy_id: str | None = None


@dataclass(frozen=True, slots=True)
class TalkingPoint:
    utterance_id: UUID
    text: str


@dataclass(frozen=True, slots=True)
class Concession:
    utterance_id: UUID
    text: str


@dataclass(frozen=True, slots=True)
class UtteranceMetadata:
    """Observational signals per utterance — tone, stance, etc. All fields
    default to None: the model emits null when unsure, and unknown enum
    values are normalized to None during parsing. `bs_meter_reason` and
    `polygraph_reason` carry transcript-quoting explanations when their
    respective signals fire (drive the hover text on the warning
    indicators)."""

    tone: Tone | None = None
    sincerity: Level | None = None
    confidence: Level | None = None
    stance: Stance | None = None
    heat: Heat | None = None
    claim_type: ClaimType | None = None
    bs_meter: BsLevel | None = None
    bs_meter_reason: str | None = None
    polygraph: Polygraph | None = None
    polygraph_reason: str | None = None


@dataclass(frozen=True, slots=True)
class AnalysisResult:
    utterance_id: UUID
    fallacies: tuple[FallacyHit, ...] = ()
    counter: CounterArgument | None = None
    talking_point: TalkingPoint | None = None
    concession: Concession | None = None
    metadata: UtteranceMetadata | None = None
