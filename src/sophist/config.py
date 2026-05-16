"""Configuration loading and validation. Windows + NVIDIA, no other options."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import structlog
import yaml
from pydantic import BaseModel, Field

logger = structlog.get_logger(__name__)


class CaptureConfig(BaseModel):
    # Deprecated alias for `loopback_device_index`. Older configs set this;
    # `load_config` migrates the value forward and logs a one-line warning.
    # Will be removed in v0.2.
    device_index: int | None = None
    # WASAPI loopback device index. null = default playback device's loopback.
    # Run `sophist list-devices` to see all options.
    loopback_device_index: int | None = None
    # WASAPI input (microphone) device index. null = mic capture disabled —
    # Sophist hears only other parties through your speakers. Set this if you
    # want Sophist to see both sides of the conversation (your own voice AND
    # the other parties' voices).
    mic_device_index: int | None = None
    # Display name used in transcript cards for the local user's voice. Can
    # also be changed at runtime via the speakers tab.
    mic_display_name: str = "You"
    sample_rate: int = 16000


class TranscriptionConfig(BaseModel):
    # faster-whisper model. Default `large-v3` is the right choice on a 4090.
    # Other valid values: tiny, base, small, medium, distil-large-v3.
    model: str = "large-v3"
    english_only: bool = True
    # float16 for CUDA. We don't ship a CPU fallback.
    compute_type: Literal["float16", "int8_float16", "float32"] = "float16"
    vad_silence_seconds: float = Field(default=0.8, ge=0.2, le=5.0)
    # Minimum chunk duration before *full diarization*. pyannote 3.1 needs
    # several seconds of context to discriminate speakers reliably; shorter
    # windows produce phantom labels. 3.0 is the sweet spot now that the
    # per-segment embedding registry catches the residual fragmentation.
    min_chunk_seconds: float = Field(default=3.0, ge=1.0, le=15.0)
    # Floor for the bypass path: chunks between this and `min_chunk_seconds`
    # are too short for stable diarization but too long to discard outright.
    # They skip the diarizer entirely and get attributed to the most-recent
    # speaker via the registry's recency fallback (or, for clearly distinct
    # voices, get a new label via the lenient cosine threshold).
    # Chunks below this duration are pure noise — still dropped.
    min_bypass_seconds: float = Field(default=0.8, ge=0.3, le=2.0)


class DiarizationConfig(BaseModel):
    # Required. Get a free token at https://huggingface.co/settings/tokens
    # and accept the model terms at
    # https://huggingface.co/pyannote/speaker-diarization-3.1
    # AND https://huggingface.co/pyannote/wespeaker-voxceleb-resnet34-LM
    # (Sophist loads both — the latter for per-segment embeddings.)
    hf_token: str = ""
    # Estimated max distinct speakers. Helps stability. null = let pyannote decide.
    max_speakers: int | None = 6
    # Cosine-similarity threshold for matching a segment to an existing speaker
    # via per-segment embeddings. Lower = more permissive (fewer phantom
    # speakers, more merge risk). Higher = stricter (more phantom speakers,
    # less merge risk). 0.65 is the right default on the wespeaker embedding
    # space for typical Discord/Zoom audio (some compression, some background
    # noise). Raise to 0.70+ for clean studio audio; lower to 0.60 if you're
    # still seeing same-speaker fragmentation.
    embedding_threshold: float = Field(default=0.65, ge=0.3, le=0.95)
    # Tighter threshold for short utterances (backchannels like "yeah", "right").
    # Their embeddings are noisier; require stronger evidence to match.
    embedding_threshold_short: float = Field(default=0.85, ge=0.5, le=0.99)
    # Anything shorter than this gets the short-utterance threshold + recency
    # fallback. Tuned to the typical "yeah" / "right" / "mhm" duration.
    short_segment_seconds: float = Field(default=1.5, ge=0.5, le=3.0)
    # If a short segment fails to match a centroid above the high threshold,
    # inherit whoever spoke within the last N seconds rather than creating a
    # new label. This catches the backchannel-fragmentation pattern.
    recent_fallback_seconds: float = Field(default=3.0, ge=0.5, le=10.0)


class LLMConfig(BaseModel):
    endpoint: str = "http://localhost:11434"
    # Default: qwen2.5:14b-instruct-q4_K_M. Per docs/issues.md §4c, smaller
    # models hedge instead of arguing — 14b is the sweet spot on a 4090 for
    # rebuttal quality while still leaving ~8 GB free for Whisper + pyannote.
    # Pull with:
    #   ollama pull qwen2.5:14b-instruct-q4_K_M
    #
    # Model picker (better → faster, more VRAM → less):
    #   qwen2.5:14b-instruct-q4_K_M   — recommended on 24 GB cards (default)
    #   qwen2.5:7b-instruct-q4_K_M    — surprisingly strong for size
    #   qwen2.5:3b-instruct           — fast, weaker counter-arguments
    #   llama3.1:8b-instruct-q4_K_M   — fallacy-classification only
    #   gemma2:9b-instruct-q4_K_M     — different failure modes, worth A/B'ing
    model: str = "qwen2.5:14b-instruct-q4_K_M"
    # Cap on tokens the LLM may generate per call. Counter-arguments are
    # 2-3 sentences anyway and useful responses run ~100-150 tokens; 200
    # gives headroom without letting the model rant. Higher → slower
    # rendering. Don't go above ~300 unless you really want longer answers.
    max_tokens: int = 200
    temperature: float = 0.4
    context_window_lines: int = 20
    # Don't fire the LLM unless regex flagged something OR this many new lines
    # have accumulated. Saves compute.
    min_lines_to_trigger: int = 6


class AnalysisConfig(BaseModel):
    patterns_file: str | None = "config/patterns.yaml"
    min_confidence: Literal["low", "medium", "high"] = "medium"
    include_counter_arguments: bool = True
    include_talking_points: bool = True
    # Cap on LLM calls per rolling 60-second window. The pipeline always
    # *attempts* to analyze every utterance; once this budget is exhausted,
    # excess utterances are skipped with reason=rate_limited and rely on
    # the regex layer alone. Tune up for sparse conversations, down for
    # rapid-fire ones. 20/min ≈ one every 3s, fine for qwen2.5:3b.
    max_llm_calls_per_minute: int = Field(default=20, ge=1, le=120)
    # Maximum LLM calls in flight at the same time. Ollama serializes
    # requests internally (unless OLLAMA_NUM_PARALLEL is set), so firing
    # several concurrent calls just queues them at Ollama's side. With
    # ~14s/call and the per-minute rate-limit alone, queued calls can blow
    # past httpx's 60s timeout. Cap concurrency to bound the worst-case
    # queue depth. Bump to 3-4 if you've raised OLLAMA_NUM_PARALLEL.
    max_concurrent_llm_calls: int = Field(default=2, ge=1, le=32)
    # Per-speaker cool-down: skip LLM analysis on same-speaker continuation
    # utterances until at least this many seconds have passed since their
    # last LLM call. Superseded by turn aggregation (below) — kept for users
    # who disable that. Set to 0 by default since the aggregator is on.
    same_speaker_cooldown_seconds: float = Field(default=0.0, ge=0, le=120.0)
    # Turn aggregation: instead of analyzing each VAD chunk in isolation,
    # buffer same-speaker utterances into a turn and analyze the combined
    # text when the turn closes. Closes on speaker change, silence > N
    # seconds, or a hard duration cap. Eliminates the "wait, that fragment
    # is just half a sentence" false-positive pattern.
    turn_silence_seconds: float = Field(default=8.0, ge=0.01, le=60.0)
    # Hard cap on turn duration. A monologue still gets analyzed every N
    # seconds rather than waiting indefinitely for the speaker to stop.
    turn_max_seconds: float = Field(default=30.0, ge=0.1, le=300.0)
    # Skip LLM entirely for turns under this word count. Higher = more
    # selective (analyze only substantive turns), lower = more coverage
    # but more noise on filler. 12 catches "I'm working on like that, I
    # just invested like." (mostly filler) while letting through "I have
    # the codex, I have the club, I have like three PCs here." (a list).
    turn_min_words: int = Field(default=12, ge=1, le=100)
    # Conversation synthesis: a "forest, not trees" overview card pinned to
    # the top of the stream. Refreshes every N seconds while capture is
    # running, summarizing recent utterances + flagging where the persona's
    # side stands. Set to 0 to disable.
    synthesis_interval_seconds: float = Field(default=45.0, ge=0, le=600.0)
    # How many recent utterances the synthesizer sees per call. Bigger
    # window = better continuity but slower + more tokens. 30 is roughly
    # 2-3 minutes of dialogue.
    synthesis_context_lines: int = Field(default=30, ge=5, le=100)


class PersonaConfig(BaseModel):
    text: str = ""
    strict_mode: bool = False
    history_path: str = "config/persona_history.yaml"


class ServerConfig(BaseModel):
    # Localhost only by default. Change to 0.0.0.0 if you want LAN access.
    host: str = "127.0.0.1"
    port: int = 8765
    auth_token: str | None = None
    auto_open_browser: bool = True


class LoggingConfig(BaseModel):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    format: Literal["pretty", "json"] = "pretty"
    file: str | None = None


class Config(BaseModel):
    capture: CaptureConfig = CaptureConfig()
    transcription: TranscriptionConfig = TranscriptionConfig()
    diarization: DiarizationConfig = DiarizationConfig()
    llm: LLMConfig = LLMConfig()
    analysis: AnalysisConfig = AnalysisConfig()
    persona: PersonaConfig = PersonaConfig()
    server: ServerConfig = ServerConfig()
    logging: LoggingConfig = LoggingConfig()


def load_config(path: str | Path = "config/config.yaml") -> Config:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Config not found at {p}. Run:\n"
            f"  copy config\\config.example.yaml config\\config.yaml\n"
            f"and edit it (the Hugging Face token for diarization is the only required field)."
        )
    with p.open("r") as f:
        raw = yaml.safe_load(f) or {}
    cfg = Config(**raw)
    # Back-compat for the pre-mic config field `capture.device_index`. If the
    # user hasn't set the new `loopback_device_index`, promote the old value
    # and warn loudly once. Drop the alias entirely in v0.2.
    if cfg.capture.device_index is not None and cfg.capture.loopback_device_index is None:
        logger.warning(
            "config.deprecated_field",
            field="capture.device_index",
            replacement="capture.loopback_device_index",
            value=cfg.capture.device_index,
        )
        cfg = cfg.model_copy(update={
            "capture": cfg.capture.model_copy(update={
                "loopback_device_index": cfg.capture.device_index,
            }),
        })
    return cfg
