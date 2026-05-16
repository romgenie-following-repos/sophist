"""Tests for the per-segment speaker registry.

Exercises the new resolve_segment API: cosine matching, EWMA updates,
short-segment strict threshold, recency fallback for backchannels, and
reset on capture restart. No GPU needed — embeddings are synthesized.
"""

from __future__ import annotations

import numpy as np

from sophist.diarization.base import SpeakerSegment
from sophist.diarization.speaker_registry import USER_LABEL, SpeakerRegistry


def _seg(start: float, end: float, raw: str = "SPEAKER_00") -> SpeakerSegment:
    return SpeakerSegment(speaker_label=raw, start_seconds=start, end_seconds=end)


def _vec(*values: float) -> np.ndarray:
    """Synthesized embedding. Only direction matters for cosine similarity."""
    return np.array(values, dtype=np.float32)


class FakeClock:
    def __init__(self, t0: float = 1000.0) -> None:
        self.t = t0

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


# -------- Basic identity matching --------

def test_first_speaker_gets_speaker_a():
    reg = SpeakerRegistry()
    label = reg.resolve_segment(_seg(0.0, 2.0), _vec(1, 0, 0))
    assert label == "Speaker_A"


def test_same_voice_inherits_existing_label():
    reg = SpeakerRegistry()
    reg.resolve_segment(_seg(0.0, 2.0), _vec(1, 0, 0))
    # Nearly identical embedding — cosine ~1.0, well above default 0.70.
    label = reg.resolve_segment(_seg(3.0, 5.0), _vec(0.99, 0.05, 0))
    assert label == "Speaker_A"


def test_dissimilar_voice_spawns_new_label():
    reg = SpeakerRegistry()
    reg.resolve_segment(_seg(0.0, 2.0), _vec(1, 0, 0))
    # Orthogonal — cosine 0.0, below 0.70 threshold.
    label = reg.resolve_segment(_seg(3.0, 5.0), _vec(0.0, 1, 0))
    assert label == "Speaker_B"


def test_threshold_is_configurable():
    """Tightening the threshold should reject what a looser one accepts."""
    # Loose threshold accepts a 0.6-cosine match.
    loose = SpeakerRegistry(threshold=0.5)
    loose.resolve_segment(_seg(0.0, 2.0), _vec(1, 0, 0))
    # cosine((1,0,0), (0.6, 0.8, 0)) = 0.6
    label_loose = loose.resolve_segment(_seg(3.0, 5.0), _vec(0.6, 0.8, 0))
    assert label_loose == "Speaker_A"

    # Strict threshold rejects the same match.
    strict = SpeakerRegistry(threshold=0.9)
    strict.resolve_segment(_seg(0.0, 2.0), _vec(1, 0, 0))
    label_strict = strict.resolve_segment(_seg(3.0, 5.0), _vec(0.6, 0.8, 0))
    assert label_strict == "Speaker_B"


# -------- Short-segment strict threshold --------

def test_short_segment_uses_strict_threshold():
    """A short segment with similarity in (0.70, 0.85) should NOT match a
    centroid — it falls between the two thresholds and goes to fallback."""
    clock = FakeClock()
    reg = SpeakerRegistry(
        threshold=0.70, threshold_short=0.85,
        short_segment_seconds=1.5,
        recent_fallback_seconds=3.0,
        clock=clock,
    )
    # First segment is long: trains Speaker_A's centroid.
    reg.resolve_segment(_seg(0.0, 2.0), _vec(1, 0, 0))
    clock.advance(60.0)  # past the recency fallback window
    # Short segment whose cosine is in the strict-threshold gap. Should NOT
    # match (since recency expired), so should spawn Speaker_B.
    boundary = _vec(0.75, 0.66, 0)  # cosine to (1,0,0) ~0.75
    label = reg.resolve_segment(_seg(60.0, 60.5), boundary)
    assert label == "Speaker_B", "Short segment under strict threshold should not match"


def test_long_segment_matches_in_relaxed_threshold_band():
    """The same 0.75-cosine embedding that fails for short segments should
    pass for long segments (> short_segment_seconds)."""
    clock = FakeClock()
    reg = SpeakerRegistry(
        threshold=0.70, threshold_short=0.85,
        short_segment_seconds=1.5,
        clock=clock,
    )
    reg.resolve_segment(_seg(0.0, 2.0), _vec(1, 0, 0))
    clock.advance(60.0)
    boundary = _vec(0.75, 0.66, 0)  # cosine ~0.75
    # 2-second segment — uses the lenient 0.70 threshold.
    label = reg.resolve_segment(_seg(60.0, 62.0), boundary)
    assert label == "Speaker_A"


# -------- Recency fallback for backchannels --------

def test_short_unmatched_segment_inherits_recent_speaker():
    """The yeah/right pattern: short segment, embedding too noisy to match
    above 0.85, but A was just speaking — inherit A."""
    clock = FakeClock()
    reg = SpeakerRegistry(
        threshold=0.70, threshold_short=0.85,
        short_segment_seconds=1.5,
        recent_fallback_seconds=3.0,
        clock=clock,
    )
    # A speaks (long segment trains centroid).
    reg.resolve_segment(_seg(0.0, 3.0), _vec(1, 0, 0))
    clock.advance(0.5)  # 500ms later, well within recency window
    # Short backchannel with noisy embedding (orthogonal — no centroid match).
    label = reg.resolve_segment(_seg(3.5, 4.0), _vec(0, 1, 0))
    assert label == "Speaker_A", "Short unmatched segment should inherit recent speaker"


def test_recency_fallback_expires():
    """If too much time has passed since the last speaker, a short noisy
    segment should spawn a new speaker rather than inheriting stale recency."""
    clock = FakeClock()
    reg = SpeakerRegistry(
        threshold=0.70, threshold_short=0.85,
        short_segment_seconds=1.5,
        recent_fallback_seconds=3.0,
        clock=clock,
    )
    reg.resolve_segment(_seg(0.0, 3.0), _vec(1, 0, 0))
    clock.advance(10.0)  # well past the 3s fallback window
    label = reg.resolve_segment(_seg(10.0, 10.4), _vec(0, 1, 0))
    assert label == "Speaker_B"


def test_recency_fallback_does_not_pollute_centroid():
    """A short segment inherited via recency should NOT update the matched
    speaker's centroid — the embedding is too noisy to be trusted."""
    clock = FakeClock()
    reg = SpeakerRegistry(clock=clock)
    reg.resolve_segment(_seg(0.0, 3.0), _vec(1, 0, 0))
    original = reg._centroids["Speaker_A"].vector.copy()
    clock.advance(0.5)
    # Noisy short segment, falls back to A.
    reg.resolve_segment(_seg(3.5, 4.0), _vec(-1, 0, 0))  # opposite direction
    after = reg._centroids["Speaker_A"].vector
    # Centroid should be unchanged (no EWMA blend with the noisy embedding).
    assert np.allclose(after, original), "Recency fallback must not pollute centroid"


def test_long_segment_unmatched_spawns_new_even_with_recent_speaker():
    """A long segment that fails the lenient threshold creates a new
    speaker even if someone was just speaking — long segments have
    reliable embeddings, so a real mismatch is a real new speaker."""
    clock = FakeClock()
    reg = SpeakerRegistry(
        threshold=0.70, recent_fallback_seconds=3.0, clock=clock,
    )
    reg.resolve_segment(_seg(0.0, 3.0), _vec(1, 0, 0))
    clock.advance(0.5)
    label = reg.resolve_segment(_seg(3.5, 6.0), _vec(0, 1, 0))
    assert label == "Speaker_B"


# -------- EWMA centroid behavior --------

def test_ewma_centroid_drifts_toward_new_observations():
    reg = SpeakerRegistry(ewma_alpha=0.5)
    reg.resolve_segment(_seg(0.0, 2.0), _vec(1, 0, 0))
    reg.resolve_segment(_seg(3.0, 5.0), _vec(0.9, 0.4, 0))
    centroid = reg._centroids["Speaker_A"].vector
    assert centroid[1] > 0.1, "Centroid should pick up the second observation"


def test_centroid_observation_count_tracks_matches():
    reg = SpeakerRegistry()
    reg.resolve_segment(_seg(0.0, 2.0), _vec(1, 0, 0))
    reg.resolve_segment(_seg(3.0, 5.0), _vec(0.99, 0.01, 0))
    reg.resolve_segment(_seg(6.0, 8.0), _vec(0.98, 0.02, 0))
    assert reg._centroids["Speaker_A"].observations == 3


# -------- Embedding-absent handling --------

def test_no_embedding_with_recent_speaker_uses_fallback():
    """If the embedder returns None for any reason, treat like an unmatched
    short segment — fall back to the recent speaker."""
    clock = FakeClock()
    reg = SpeakerRegistry(recent_fallback_seconds=3.0, clock=clock)
    reg.resolve_segment(_seg(0.0, 2.0), _vec(1, 0, 0))
    clock.advance(0.5)
    label = reg.resolve_segment(_seg(2.5, 3.0), None)
    assert label == "Speaker_A"


def test_no_embedding_no_recent_speaker_spawns_new():
    reg = SpeakerRegistry()
    label = reg.resolve_segment(_seg(0.0, 2.0), None)
    assert label == "Speaker_A"  # very first speaker


# -------- Reset --------

def test_reset_clears_all_state():
    reg = SpeakerRegistry()
    reg.resolve_segment(_seg(0.0, 2.0), _vec(1, 0, 0))
    reg.resolve_segment(_seg(3.0, 5.0), _vec(0, 1, 0))
    reg.rename("Speaker_A", "Alice")
    assert reg.get_display_name("Speaker_A") == "Alice"

    reg.reset()

    # Brand new speaker after reset gets Speaker_A again.
    label = reg.resolve_segment(_seg(0.0, 2.0), _vec(0.5, 0.5, 0.7))
    assert label == "Speaker_A"
    # Display name from previous session is gone.
    assert reg.get_display_name("Speaker_A") == "Speaker_A"


# -------- Snapshot / rename --------

def test_snapshot_includes_similarity_and_segment_count():
    reg = SpeakerRegistry()
    reg.resolve_segment(_seg(0.0, 2.0), _vec(1, 0, 0))
    reg.resolve_segment(_seg(3.0, 5.0), _vec(0.99, 0.05, 0))
    snap = {row["stable_label"]: row for row in reg.snapshot()}
    assert "Speaker_A" in snap
    assert snap["Speaker_A"]["segments"] == 2
    # The second observation's similarity was well above threshold.
    assert snap["Speaker_A"]["similarity"] > 0.95


def test_rename_persists_until_reset():
    reg = SpeakerRegistry()
    reg.resolve_segment(_seg(0.0, 2.0), _vec(1, 0, 0))
    reg.rename("Speaker_A", "Alice")
    assert reg.get_display_name("Speaker_A") == "Alice"
    # New utterance from the same speaker keeps the name.
    reg.resolve_segment(_seg(3.0, 5.0), _vec(0.99, 0.05, 0))
    assert reg.get_display_name("Speaker_A") == "Alice"


# -------- Realistic scenario --------

# -------- noisy=True (bypass chunks) --------

def test_noisy_flag_triggers_recency_fallback_on_long_segment():
    """A long segment with an orthogonal (unmatched) embedding normally
    spawns a new speaker — there's no recency fallback for long segments.
    With noisy=True (bypass-chunk path), the strict threshold fails AND
    the recency fallback fires, attributing to the recent speaker."""
    clock = FakeClock()
    reg = SpeakerRegistry(
        threshold=0.70, threshold_short=0.85,
        short_segment_seconds=1.5,
        recent_fallback_seconds=3.0,
        clock=clock,
    )
    # Train Speaker_A with a long segment.
    reg.resolve_segment(_seg(0.0, 3.0), _vec(1, 0, 0))
    clock.advance(0.5)  # within recency window

    # 3s "bypass" segment with orthogonal embedding (cosine = 0).
    # noisy=True forces the short/strict path: fails 0.85 strict → recency → Speaker_A.
    label = reg.resolve_segment(_seg(3.5, 6.5), _vec(0, 1, 0), noisy=True)
    assert label == "Speaker_A"


def test_noisy_flag_without_recent_still_creates_new_speaker():
    """noisy=True doesn't suppress new-speaker creation when the recency
    window has expired — we still spawn rather than misattribute."""
    clock = FakeClock()
    reg = SpeakerRegistry(
        threshold=0.70, threshold_short=0.85,
        recent_fallback_seconds=3.0,
        clock=clock,
    )
    reg.resolve_segment(_seg(0.0, 3.0), _vec(1, 0, 0))
    clock.advance(10.0)  # past recency window
    label = reg.resolve_segment(_seg(10.0, 13.0), _vec(0, 1, 0), noisy=True)
    assert label == "Speaker_B"


def test_noisy_flag_does_not_pollute_centroid_via_fallback():
    """A noisy=True segment that falls back via recency should NOT update
    the matched speaker's centroid — same behavior as the existing short-
    segment recency-fallback path. Prevents bypass-chunk audio (noisy by
    construction) from drifting an established centroid."""
    clock = FakeClock()
    reg = SpeakerRegistry(clock=clock)
    reg.resolve_segment(_seg(0.0, 3.0), _vec(1, 0, 0))
    original = reg._centroids["Speaker_A"].vector.copy()
    clock.advance(0.5)
    # 3s noisy segment with opposite-direction embedding falls back to A.
    reg.resolve_segment(_seg(3.5, 6.5), _vec(-1, 0, 0), noisy=True)
    after = reg._centroids["Speaker_A"].vector
    assert np.allclose(after, original), "Recency fallback must not pollute centroid"


def test_non_noisy_long_segment_still_uses_lenient_threshold():
    """Regression guard: the normal (non-noisy) path must NOT have changed.
    A long segment with cosine 0.75 should still match at the lenient 0.70."""
    clock = FakeClock()
    reg = SpeakerRegistry(
        threshold=0.70, threshold_short=0.85,
        short_segment_seconds=1.5,
        clock=clock,
    )
    reg.resolve_segment(_seg(0.0, 3.0), _vec(1, 0, 0))
    clock.advance(60.0)  # past recency
    # cosine to (1,0,0) is 0.75 with this vector.
    embedding = _vec(0.75, np.sqrt(1 - 0.5625).astype(np.float32), 0)
    label = reg.resolve_segment(_seg(60.0, 63.0), embedding, noisy=False)
    assert label == "Speaker_A"


# -------- Reserved Speaker_USER label (mic seeding) --------

def test_seed_user_creates_reserved_label():
    reg = SpeakerRegistry()
    reg.seed_user(_vec(1, 0, 0))
    assert USER_LABEL in reg._centroids
    # First seed sets the centroid directly.
    assert np.allclose(reg._centroids[USER_LABEL].vector, _vec(1, 0, 0))
    assert reg._centroids[USER_LABEL].observations == 1


def test_seed_user_updates_existing_centroid_via_ewma():
    reg = SpeakerRegistry(ewma_alpha=0.5)
    reg.seed_user(_vec(1, 0, 0))
    reg.seed_user(_vec(0, 1, 0))
    # EWMA blends toward the new observation. With alpha=0.5: vector = 0.5*(1,0,0) + 0.5*(0,1,0).
    centroid = reg._centroids[USER_LABEL].vector
    assert centroid[0] > 0.4 and centroid[1] > 0.4
    assert reg._centroids[USER_LABEL].observations == 2


def test_user_label_does_not_collide_with_enumerated_labels():
    """`_next_label()` enumerates Speaker_A..Speaker_Z then Speaker_26+. It
    must never produce `Speaker_USER`, otherwise a freshly-spawned loopback
    speaker would clobber the user's reserved centroid."""
    reg = SpeakerRegistry()
    # Burn through more enumerated labels than the alphabet to exercise the
    # numeric-index branch too.
    for _ in range(60):
        label = reg._next_label()
        assert label != USER_LABEL


def test_seeded_user_absorbs_matching_loopback_segment():
    """The whole point of seed_user: a loopback segment whose embedding is
    close to the user's mic embedding gets attributed to Speaker_USER rather
    than spawning a phantom speaker."""
    reg = SpeakerRegistry()
    reg.seed_user(_vec(1, 0, 0))
    # Loopback segment with a slightly-drifted version of the same voice
    # (cosine ~0.95). Should match Speaker_USER, not spawn Speaker_A.
    label = reg.resolve_segment(_seg(0.0, 2.0), _vec(0.95, 0.1, 0))
    assert label == USER_LABEL


def test_user_centroid_cleared_on_reset():
    """Sessions are independent — reset() wipes the user centroid too. The
    next mic chunk re-seeds it."""
    reg = SpeakerRegistry()
    reg.seed_user(_vec(1, 0, 0))
    assert USER_LABEL in reg._centroids
    reg.reset()
    assert USER_LABEL not in reg._centroids


def test_four_speaker_conversation_yields_four_labels():
    """The acceptance criterion from docs/issues.md §1b: 4 real speakers
    across many chunks should produce ~4 distinct labels."""
    clock = FakeClock()
    reg = SpeakerRegistry(clock=clock)

    # Four distinct voice embeddings.
    voices = {
        "alice":   _vec(1.0, 0.1, 0.1, 0.0),
        "bob":     _vec(0.1, 1.0, 0.1, 0.0),
        "charlie": _vec(0.1, 0.1, 1.0, 0.0),
        "diane":   _vec(0.0, 0.0, 0.1, 1.0),
    }

    # Simulate 20 turns of conversation. Each turn: pick a speaker, slight
    # voice drift (±5% per-component noise), 1-3s duration.
    rng = np.random.default_rng(42)
    order = ["alice", "bob", "charlie", "alice", "diane", "bob", "alice",
             "charlie", "bob", "alice", "diane", "charlie", "alice", "bob",
             "diane", "alice", "charlie", "bob", "alice", "diane"]
    labels_seen: set[str] = set()
    for i, who in enumerate(order):
        base = voices[who]
        # Add per-utterance drift so the embeddings aren't artificially identical.
        noisy = base + rng.normal(0, 0.05, size=base.shape).astype(np.float32)
        duration = 1.0 + rng.uniform(0, 2.0)
        seg = _seg(clock(), clock() + duration)
        label = reg.resolve_segment(seg, noisy)
        labels_seen.add(label)
        clock.advance(duration + 0.5)  # half-second pause between turns

    # Acceptance: ≤ actual_speakers + 1 distinct labels.
    assert len(labels_seen) <= 5, f"Too many labels: {sorted(labels_seen)}"
    # And realistically should be exactly 4.
    assert len(labels_seen) == 4, f"Expected 4 labels, got {sorted(labels_seen)}"
