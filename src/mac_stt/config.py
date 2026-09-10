from __future__ import annotations

import os
from dataclasses import dataclass


DEFAULT_MODEL = "Qwen/Qwen3-ASR-0.6B"
DEFAULT_ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B"


@dataclass(frozen=True)
class RuntimeConfig:
    model: str = DEFAULT_MODEL
    aligner: str = DEFAULT_ALIGNER
    device: str = "auto"
    max_batch_size: int = 1
    max_new_tokens: int = 2048
    vad_model: str = "fsmn-vad"
    speaker_model: str = "cam++"
    speech_device: str = "cpu"
    target_chunk_ms: int = 45_000
    max_chunk_ms: int = 75_000
    max_gap_ms: int = 1_200
    chunk_overlap_ms: int = 1_000
    speaker_merge_threshold: float = 0.78
    num_speakers: int | None = None

    def __post_init__(self) -> None:
        if self.target_chunk_ms <= 0:
            raise ValueError("target_chunk_ms must be positive")
        if self.max_chunk_ms < self.target_chunk_ms:
            raise ValueError("max_chunk_ms must be greater than or equal to target_chunk_ms")
        if self.max_gap_ms < 0:
            raise ValueError("max_gap_ms must not be negative")
        if not 0 <= self.chunk_overlap_ms < self.target_chunk_ms:
            raise ValueError("chunk_overlap_ms must be between 0 and target_chunk_ms")
        if not 0 < self.speaker_merge_threshold < 1:
            raise ValueError("speaker_merge_threshold must be between 0 and 1")
        if self.num_speakers is not None and self.num_speakers < 1:
            raise ValueError("num_speakers must be positive")

    @classmethod
    def from_env(cls) -> "RuntimeConfig":
        return cls(
            model=os.getenv("MAC_STT_MODEL", DEFAULT_MODEL),
            aligner=os.getenv("MAC_STT_ALIGNER", DEFAULT_ALIGNER),
            device=os.getenv("MAC_STT_DEVICE", "auto"),
            max_batch_size=int(os.getenv("MAC_STT_MAX_BATCH_SIZE", "1")),
            max_new_tokens=int(os.getenv("MAC_STT_MAX_NEW_TOKENS", "2048")),
            vad_model=os.getenv("MAC_STT_VAD_MODEL", "fsmn-vad"),
            speaker_model=os.getenv("MAC_STT_SPEAKER_MODEL", "cam++"),
            speech_device=os.getenv("MAC_STT_SPEECH_DEVICE", "cpu"),
            target_chunk_ms=int(os.getenv("MAC_STT_TARGET_CHUNK_MS", "45000")),
            max_chunk_ms=int(os.getenv("MAC_STT_MAX_CHUNK_MS", "75000")),
            max_gap_ms=int(os.getenv("MAC_STT_MAX_GAP_MS", "1200")),
            chunk_overlap_ms=int(os.getenv("MAC_STT_CHUNK_OVERLAP_MS", "1000")),
            speaker_merge_threshold=float(
                os.getenv("MAC_STT_SPEAKER_MERGE_THRESHOLD", "0.78")
            ),
            num_speakers=_optional_positive_int(os.getenv("MAC_STT_NUM_SPEAKERS")),
        )


def _optional_positive_int(value: str | None) -> int | None:
    if value is None or not value.strip():
        return None
    parsed = int(value)
    if parsed < 1:
        raise ValueError("MAC_STT_NUM_SPEAKERS must be positive")
    return parsed


def resolve_device(requested: str, torch_module) -> str:
    if requested != "auto":
        return requested
    if torch_module.backends.mps.is_available():
        return "mps"
    return "cpu"
