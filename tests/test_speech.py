import numpy as np

from mac_stt.models import Segment
from mac_stt.speech import TimeSpan, assign_speakers, group_segments, merge_vad_spans


def test_merge_vad_spans_keeps_absolute_offsets() -> None:
    samples = np.zeros(16_000 * 10, dtype=np.float32)
    chunks = merge_vad_spans(
        [TimeSpan(1000, 3000), TimeSpan(5000, 9000)],
        samples,
        target_chunk_ms=6000,
        max_chunk_ms=6000,
        max_gap_ms=1000,
        overlap_ms=500,
    )

    assert [(chunk.start_ms, chunk.end_ms) for chunk in chunks] == [
        (1000, 3000),
        (5000, 9000),
    ]


def test_merge_vad_spans_splits_a_long_speech_span() -> None:
    samples = np.zeros(16_000 * 10, dtype=np.float32)

    chunks = merge_vad_spans(
        [TimeSpan(1000, 9000)],
        samples,
        target_chunk_ms=3000,
        max_chunk_ms=3000,
        max_gap_ms=1000,
        overlap_ms=500,
    )

    assert [
        (chunk.start_ms, chunk.content_start_ms, chunk.end_ms) for chunk in chunks
    ] == [
        (1000, 1000, 4000),
        (3500, 4000, 7000),
        (6500, 7000, 9000),
    ]


def test_merge_vad_spans_splits_on_long_silence() -> None:
    samples = np.zeros(16_000 * 10, dtype=np.float32)

    chunks = merge_vad_spans(
        [TimeSpan(0, 2000), TimeSpan(5000, 7000)],
        samples,
        target_chunk_ms=6000,
        max_chunk_ms=8000,
        max_gap_ms=1000,
        overlap_ms=500,
    )

    assert [(chunk.start_ms, chunk.end_ms) for chunk in chunks] == [
        (0, 2000),
        (5000, 7000),
    ]


def test_assign_speakers_uses_largest_overlap() -> None:
    segments = [Segment("hello", 900, 2100)]
    turns = [(0, 1000, 0), (1000, 3000, 1)]

    assert assign_speakers(segments, turns)[0].speaker == "SPK_1"


def test_group_segments_stops_at_speaker_change() -> None:
    segments = [
        Segment("안녕", 0, 300, "SPK_0"),
        Segment("하세요", 300, 700, "SPK_0"),
        Segment("반갑습니다", 700, 1200, "SPK_1"),
    ]

    grouped = group_segments(segments)

    assert [item.text for item in grouped] == ["안녕 하세요", "반갑습니다"]
    assert [item.speaker for item in grouped] == ["SPK_0", "SPK_1"]
