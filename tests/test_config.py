from types import SimpleNamespace

import pytest

from mac_stt.config import RuntimeConfig, resolve_device
from mac_stt.engine import (
    _merge_overlapping_text,
    _model_audio_path,
    _segments_from_alignment,
)


class _Mps:
    def __init__(self, available: bool) -> None:
        self._available = available

    def is_available(self) -> bool:
        return self._available


class _Backends:
    def __init__(self, available: bool) -> None:
        self.mps = _Mps(available)


class _Torch:
    def __init__(self, available: bool) -> None:
        self.backends = _Backends(available)


def test_auto_prefers_mps() -> None:
    assert resolve_device("auto", _Torch(True)) == "mps"


def test_auto_falls_back_to_cpu() -> None:
    assert resolve_device("auto", _Torch(False)) == "cpu"


def test_explicit_device_is_preserved() -> None:
    assert resolve_device("cpu", _Torch(True)) == "cpu"


def test_wav_does_not_require_conversion(tmp_path) -> None:
    source = tmp_path / "sample.wav"
    source.write_bytes(b"RIFF")

    with _model_audio_path(source) as resolved:
        assert resolved == source


def test_alignment_is_clamped_to_chunk_and_zero_length_is_removed() -> None:
    alignment = [
        SimpleNamespace(text="hello", start_time=0.5, end_time=1.5),
        SimpleNamespace(text="outside", start_time=3.0, end_time=4.0),
    ]

    segments = _segments_from_alignment(
        alignment, offset_ms=10_000, max_end_ms=12_000
    )

    assert [(item.text, item.start_ms, item.end_ms) for item in segments] == [
        ("hello", 10_500, 11_500)
    ]


def test_alignment_discards_overlap_before_content_boundary() -> None:
    alignment = [
        SimpleNamespace(text="duplicate", start_time=0.0, end_time=0.5),
        SimpleNamespace(text="new", start_time=1.0, end_time=1.5),
    ]

    segments = _segments_from_alignment(
        alignment,
        offset_ms=9000,
        min_start_ms=10_000,
        max_end_ms=12_000,
    )

    assert [item.text for item in segments] == ["new"]


def test_overlapping_text_is_deduplicated() -> None:
    assert _merge_overlapping_text("오늘 회의를 시작합니다", "회의를 시작합니다 다음 안건") == (
        "오늘 회의를 시작합니다 다음 안건"
    )


def test_runtime_config_rejects_invalid_chunk_bounds() -> None:
    with pytest.raises(ValueError):
        RuntimeConfig(target_chunk_ms=60_000, max_chunk_ms=45_000)
