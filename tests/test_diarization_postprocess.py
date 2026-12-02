"""Tests for the pyannote diarization post-processor.

The post-processor (a) drops segments below the duration floor and (b)
merges consecutive same-speaker segments separated by a small gap. These
are the §1a fixes from docs/issues.md — verifying them keeps the speaker
fragmentation in check.

Pure logic. No GPU, no model load.
"""

from __future__ import annotations

from sophist.diarization.base import SpeakerSegment
from sophist.diarization.pyannote import _postprocess_segments


def _seg(label: str, start: float, end: float) -> SpeakerSegment:
    return SpeakerSegment(speaker_label=label, start_seconds=start, end_seconds=end)


def test_keeps_only_segments_at_or_above_the_duration_floor():
    zero = _seg("SPEAKER_00", 0.0, 0.0)
    brief = _seg("SPEAKER_01", 1.0, 1.2)
    boundary = _seg("SPEAKER_02", 2.0, 2.5)
    long = _seg("SPEAKER_03", 3.0, 4.0)
    another_brief = _seg("SPEAKER_04", 5.0, 5.3)

    segments = [zero, brief, boundary, long, another_brief]
    assert _postprocess_segments(segments) == [boundary, long]


def test_merges_consecutive_same_speaker_with_small_gap():
    """Two same-speaker segments separated by <300ms should merge into one,
    because pyannote splitting on a short within-utterance pause is exactly
    what creates phantom 'mid-sentence speaker change' labels."""
    segments = [
        _seg("SPEAKER_00", 0.0, 1.0),
        _seg("SPEAKER_00", 1.2, 2.0),   # 200ms gap, same speaker
    ]
    result = _postprocess_segments(segments)
    assert len(result) == 1
    assert result[0].start_seconds == 0.0
    assert result[0].end_seconds == 2.0


def test_does_not_merge_across_different_speakers():
    """A small gap between DIFFERENT speakers must stay split — that's the
    real signal."""
    segments = [
        _seg("SPEAKER_00", 0.0, 1.0),
        _seg("SPEAKER_01", 1.2, 2.0),   # 200ms gap, different speaker
    ]
    result = _postprocess_segments(segments)
    assert len(result) == 2


def test_does_not_merge_same_speaker_across_large_gap():
    """A genuine pause (>=300ms) between same-speaker segments is a real
    turn boundary; don't collapse it."""
    segments = [
        _seg("SPEAKER_00", 0.0, 1.0),
        _seg("SPEAKER_00", 2.0, 3.0),   # 1s gap, same speaker
    ]
    result = _postprocess_segments(segments)
    assert len(result) == 2


def test_merge_then_drop_in_correct_order():
    """Two sub-threshold same-speaker segments that, after merging, exceed
    the threshold should be KEPT — the merge happens before the drop pass."""
    segments = [
        _seg("SPEAKER_00", 0.0, 0.3),   # 300ms alone — would drop
        _seg("SPEAKER_00", 0.4, 0.7),   # 300ms alone — would drop; 100ms gap
    ]
    # Merged span is [0.0, 0.7] = 700ms, above the floor.
    result = _postprocess_segments(segments)
    assert len(result) == 1
    assert result[0].start_seconds == 0.0
    assert result[0].end_seconds == 0.7


def test_empty_input():
    assert _postprocess_segments([]) == []
