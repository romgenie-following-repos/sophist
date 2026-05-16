"""Cross-chunk speaker identity via per-segment voice embeddings.

Each diarized segment produces one embedding (via SpeakerEmbedder). The
registry matches segments to a session-local table of EWMA-updated centroids
using cosine similarity. Two thresholds: a permissive one for long segments
(≥ short_segment_seconds) and a strict one for short segments, where embeddings
are noisier. Short segments that fail the strict threshold fall back to the
most-recent label assigned in the last N seconds, on the theory that a brief
backchannel ("yeah", "right") almost always belongs to whoever was just
speaking — not to a brand-new identity.

The previous implementation matched per-chunk per-cluster centroids from
pyannote's diarization output, which inherited pyannote's clustering errors
and caused Speaker_26/27/28-style fragmentation. This module replaces that.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import structlog

from .base import SpeakerSegment

logger = structlog.get_logger(__name__)

_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Reserved stable label for the local microphone (the user themselves). The
# mic pipeline emits with this label unconditionally and also seeds the
# registry centroid from each mic chunk, so loopback echoes of the same
# voice match here instead of spawning a phantom Speaker_X.
USER_LABEL = "Speaker_USER"


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity. Returns 0 for degenerate vectors."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


@dataclass
class SpeakerCentroid:
    """Running representation of one speaker identity within a session.

    `vector` is an EWMA-updated embedding centroid. `last_seen_monotonic`
    drives the short-segment recency fallback. `last_similarity` is the
    cosine score from the most recent match (surfaced to the dev console).
    """

    vector: np.ndarray
    observations: int = 0
    last_seen_monotonic: float = 0.0
    last_similarity: float = 1.0


@dataclass
class SpeakerRegistry:
    # Cosine threshold for matching a long-enough segment to an existing
    # centroid. 0.65 is the default for typical compressed-audio scenarios
    # (Discord/Zoom). Raise toward 0.70-0.75 for clean studio audio.
    threshold: float = 0.65
    # Tighter threshold for short utterances — backchannel embeddings are
    # noisy and require stronger evidence.
    threshold_short: float = 0.85
    # Segments under this duration go through the strict-threshold +
    # recency-fallback path.
    short_segment_seconds: float = 1.5
    # If a short segment fails the strict threshold, inherit whoever spoke
    # within the last N seconds rather than creating a new identity.
    recent_fallback_seconds: float = 3.0
    # EWMA decay for centroid updates. Higher = newer chunks weighted more;
    # 0.3 stabilizes within a few observations while still tracking drift.
    ewma_alpha: float = 0.3
    # Injectable monotonic clock — tests substitute a FakeClock here.
    clock: Callable[[], float] = field(default=time.monotonic)
    # Private state.
    _centroids: dict[str, SpeakerCentroid] = field(default_factory=dict)
    _display_names: dict[str, str] = field(default_factory=dict)
    _next_index: int = 0

    def _next_label(self) -> str:
        if self._next_index < len(_LETTERS):
            label = f"Speaker_{_LETTERS[self._next_index]}"
        else:
            label = f"Speaker_{self._next_index}"
        self._next_index += 1
        return label

    def _most_recent_label(self) -> str | None:
        """Stable label whose centroid was assigned/updated most recently —
        used by the short-segment fallback. Returns None if no speakers exist
        OR the most recent assignment is older than the fallback window."""
        if not self._centroids:
            return None
        now = self.clock()
        most_recent: tuple[str, float] | None = None
        for label, c in self._centroids.items():
            if most_recent is None or c.last_seen_monotonic > most_recent[1]:
                most_recent = (label, c.last_seen_monotonic)
        if most_recent is None:
            return None
        if now - most_recent[1] > self.recent_fallback_seconds:
            return None
        return most_recent[0]

    def resolve_segment(
        self,
        segment: SpeakerSegment,
        embedding: np.ndarray | None,
        noisy: bool = False,
    ) -> str:
        """Map a single segment to a stable speaker label.

        Returns the stable label string. Internal state (centroid EWMA,
        last-seen timestamps, last similarity) is updated as a side effect.

        `noisy=True` callers (e.g. VAD bypass chunks — audio that was
        deemed unstable enough to skip pyannote diarization) force the
        strict-threshold + recency-fallback path regardless of nominal
        duration. Their embedding is suspect by construction; we should
        not let them spawn a new speaker on a single weak cosine match.
        """
        now = self.clock()
        duration = segment.end_seconds - segment.start_seconds
        # `noisy` callers override the duration-based routing so their
        # embeddings can't spawn phantom speakers (this was the bypass-
        # chunk fragmentation bug).
        is_short = noisy or duration < self.short_segment_seconds
        # Strict threshold for short / noisy segments; otherwise the standard one.
        effective_threshold = self.threshold_short if is_short else self.threshold

        # 1. Try cosine-similarity matching against stored centroids.
        best_label: str | None = None
        best_similarity = -1.0
        if embedding is not None and self._centroids:
            for label, c in self._centroids.items():
                sim = _cosine(embedding, c.vector)
                if sim > best_similarity:
                    best_similarity = sim
                    best_label = label

        if best_label is not None and best_similarity >= effective_threshold:
            self._update_centroid(best_label, embedding, best_similarity, now)
            logger.debug(
                "speaker.matched",
                stable=best_label,
                similarity=round(best_similarity, 3),
                duration_s=round(duration, 2),
                threshold=effective_threshold,
            )
            return best_label

        # 2. Short-segment fallback: inherit the most-recent active speaker.
        # Catches "yeah" / "right" fragmentation where the embedding is too
        # noisy to confidently match a centroid.
        if is_short:
            recent = self._most_recent_label()
            if recent is not None:
                # Update centroid timestamp only — don't pollute the EWMA with
                # a noisy short-segment embedding.
                self._centroids[recent].last_seen_monotonic = now
                self._centroids[recent].observations += 1
                logger.debug(
                    "speaker.recency_fallback",
                    stable=recent,
                    best_similarity=round(best_similarity, 3) if best_similarity >= 0 else None,
                    duration_s=round(duration, 2),
                )
                return recent

        # 3. New speaker.
        new_label = self._next_label()
        if embedding is not None:
            centroid_vec = embedding.astype(np.float32, copy=True)
        else:
            # No embedding and no recent speaker — record a zero centroid as a
            # placeholder so this label can be displayed/renamed. It won't
            # match anything in future cosine comparisons (na == 0 → 0.0).
            centroid_vec = np.zeros(0, dtype=np.float32)
        self._centroids[new_label] = SpeakerCentroid(
            vector=centroid_vec,
            observations=1,
            last_seen_monotonic=now,
            last_similarity=1.0,  # new speaker has no prior — perfect self-match
        )
        logger.info("speaker.new", stable=new_label, duration_s=round(duration, 2))
        return new_label

    def _update_centroid(
        self,
        label: str,
        embedding: np.ndarray | None,
        similarity: float,
        now: float,
    ) -> None:
        centroid = self._centroids[label]
        if embedding is not None and centroid.vector.size > 0:
            alpha = self.ewma_alpha
            centroid.vector = (
                (1.0 - alpha) * centroid.vector + alpha * embedding
            ).astype(np.float32, copy=False)
        elif embedding is not None:
            # First-time assignment (placeholder centroid existed).
            centroid.vector = embedding.astype(np.float32, copy=True)
        centroid.observations += 1
        centroid.last_seen_monotonic = now
        centroid.last_similarity = similarity

    def seed_user(self, embedding: np.ndarray) -> None:
        """Establish or update the reserved Speaker_USER centroid from mic audio.

        Called from the mic chunk path each time we have a fresh embedding.
        The loopback diarizer's subsequent `resolve_segment` calls will then
        match the user's call-app echo to this centroid (cosine ≥ threshold)
        rather than spawning a new Speaker_X.
        """
        now = self.clock()
        if USER_LABEL not in self._centroids:
            self._centroids[USER_LABEL] = SpeakerCentroid(
                vector=embedding.astype(np.float32, copy=True),
                observations=1,
                last_seen_monotonic=now,
                last_similarity=1.0,
            )
            logger.info("speaker.user_seeded", stable=USER_LABEL)
        else:
            self._update_centroid(USER_LABEL, embedding, similarity=1.0, now=now)

    def reset(self) -> None:
        """Drop all session state. Called when capture starts so each session
        begins with a clean speaker table. Display names are also cleared —
        Speaker_A in a new session is almost certainly a different real
        person than Speaker_A in the previous one, and inheriting old names
        would actively mislead."""
        self._centroids.clear()
        self._display_names.clear()
        self._next_index = 0
        logger.info("speaker_registry.reset")

    def rename(self, stable_label: str, display_name: str) -> None:
        self._display_names[stable_label] = display_name

    def get_display_name(self, stable_label: str) -> str:
        return self._display_names.get(stable_label, stable_label)

    def get_all_speakers(self) -> list[dict[str, str]]:
        speakers: list[dict[str, str]] = []
        for stable in sorted(self._centroids):
            speakers.append({
                "stable_label": stable,
                "display_name": self.get_display_name(stable),
            })
        return speakers

    def snapshot(self) -> list[dict[str, object]]:
        """Per-speaker state for the dev console: similarity + segment count."""
        rows: list[dict[str, object]] = []
        for stable in sorted(self._centroids):
            c = self._centroids[stable]
            rows.append({
                "stable_label": stable,
                "display_name": self.get_display_name(stable),
                "similarity": round(c.last_similarity, 3),
                "segments": c.observations,
            })
        return rows
