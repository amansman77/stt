from __future__ import annotations

import json
import math
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


def evaluate_files(
    reference_path: str | Path,
    hypothesis_path: str | Path,
    *,
    frame_ms: int = 100,
) -> dict[str, Any]:
    reference = _load_json(reference_path)
    hypothesis = _load_json(hypothesis_path)
    reference_text, reference_text_source = _canonical_text(reference)
    hypothesis_text, hypothesis_text_source = _canonical_text(hypothesis)
    diarization = diarization_error_rate(
        reference.get("segments", []),
        hypothesis.get("segments", []),
        frame_ms=frame_ms,
    )
    return {
        "reference": str(Path(reference_path).expanduser().resolve()),
        "hypothesis": str(Path(hypothesis_path).expanduser().resolve()),
        "cer": character_error_rate(reference_text, hypothesis_text),
        "text_source": {
            "reference": reference_text_source,
            "hypothesis": hypothesis_text_source,
        },
        "speaker_attributed_cer": speaker_attributed_cer(
            reference.get("segments", []),
            hypothesis.get("segments", []),
            diarization["speaker_mapping"],
        ),
        "diarization": diarization,
    }


def character_error_rate(reference: str, hypothesis: str) -> float:
    reference_chars = list(_normalize_text(reference))
    hypothesis_chars = list(_normalize_text(hypothesis))
    if not reference_chars:
        return 0.0 if not hypothesis_chars else 1.0
    return _edit_distance(reference_chars, hypothesis_chars) / len(reference_chars)


def diarization_error_rate(
    reference_segments: list[dict[str, Any]],
    hypothesis_segments: list[dict[str, Any]],
    *,
    frame_ms: int = 100,
) -> dict[str, Any]:
    if frame_ms < 1:
        raise ValueError("frame_ms must be positive")
    duration_ms = max(
        [int(item.get("end_ms", 0)) for item in reference_segments + hypothesis_segments]
        or [0]
    )
    frame_count = math.ceil(duration_ms / frame_ms)
    reference_frames = _speaker_frames(reference_segments, frame_count, frame_ms)
    hypothesis_frames = _speaker_frames(hypothesis_segments, frame_count, frame_ms)
    mapping = _optimal_speaker_mapping(reference_frames, hypothesis_frames)

    reference_speech = missed = false_alarm = confusion = 0
    for reference_speaker, hypothesis_speaker in zip(
        reference_frames, hypothesis_frames, strict=True
    ):
        if reference_speaker is not None:
            reference_speech += 1
        if reference_speaker is None and hypothesis_speaker is not None:
            false_alarm += 1
        elif reference_speaker is not None and hypothesis_speaker is None:
            missed += 1
        elif (
            reference_speaker is not None
            and mapping.get(hypothesis_speaker) != reference_speaker
        ):
            confusion += 1

    denominator = reference_speech or 1
    return {
        "der": (missed + false_alarm + confusion) / denominator,
        "miss_seconds": missed * frame_ms / 1000,
        "false_alarm_seconds": false_alarm * frame_ms / 1000,
        "confusion_seconds": confusion * frame_ms / 1000,
        "reference_speech_seconds": reference_speech * frame_ms / 1000,
        "speaker_mapping": mapping,
        "frame_ms": frame_ms,
    }


def speaker_attributed_cer(
    reference_segments: list[dict[str, Any]],
    hypothesis_segments: list[dict[str, Any]],
    speaker_mapping: dict[str, str],
) -> float:
    reference_texts = _texts_by_speaker(reference_segments)
    hypothesis_texts: dict[str, list[str]] = defaultdict(list)
    unmatched: list[str] = []
    for segment in sorted(hypothesis_segments, key=_segment_sort_key):
        speaker = str(segment.get("speaker", "SPK_0"))
        mapped = speaker_mapping.get(speaker)
        if mapped is None:
            unmatched.append(str(segment.get("text", "")))
        else:
            hypothesis_texts[mapped].append(str(segment.get("text", "")))

    total_reference = 0
    total_errors = len(_normalize_text(" ".join(unmatched)))
    for speaker, reference_parts in reference_texts.items():
        reference = _normalize_text(" ".join(reference_parts))
        hypothesis = _normalize_text(" ".join(hypothesis_texts.get(speaker, [])))
        total_reference += len(reference)
        total_errors += _edit_distance(list(reference), list(hypothesis))
    if total_reference == 0:
        return 0.0 if total_errors == 0 else 1.0
    return total_errors / total_reference


def _load_json(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("transcript JSON must contain an object")
    return value


def _canonical_text(transcript: dict[str, Any]) -> tuple[str, str]:
    segments = transcript.get("segments", [])
    if segments:
        return (
            " ".join(
                str(segment.get("text", "")).strip()
                for segment in sorted(segments, key=_segment_sort_key)
                if str(segment.get("text", "")).strip()
            ),
            "segments",
        )
    return str(transcript.get("text", "")), "text"


def _normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return "".join(character for character in normalized if character.isalnum())


def _edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for reference_index, reference_item in enumerate(reference, start=1):
        current = [reference_index]
        for hypothesis_index, hypothesis_item in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[hypothesis_index] + 1,
                    previous[hypothesis_index - 1]
                    + (reference_item != hypothesis_item),
                )
            )
        previous = current
    return previous[-1]


def _speaker_frames(
    segments: list[dict[str, Any]], frame_count: int, frame_ms: int
) -> list[str | None]:
    frames: list[str | None] = [None] * frame_count
    for segment in sorted(segments, key=_segment_sort_key):
        start_ms = max(0, int(segment.get("start_ms", 0)))
        end_ms = max(start_ms, int(segment.get("end_ms", start_ms)))
        speaker = str(segment.get("speaker", "SPK_0"))
        start_frame = min(frame_count, start_ms // frame_ms)
        end_frame = min(frame_count, math.ceil(end_ms / frame_ms))
        for index in range(start_frame, end_frame):
            frames[index] = speaker
    return frames


def _optimal_speaker_mapping(
    reference_frames: list[str | None], hypothesis_frames: list[str | None]
) -> dict[str, str]:
    reference_speakers = sorted({value for value in reference_frames if value is not None})
    hypothesis_speakers = sorted({value for value in hypothesis_frames if value is not None})
    if not reference_speakers or not hypothesis_speakers:
        return {}
    overlap = np.zeros((len(hypothesis_speakers), len(reference_speakers)), dtype=int)
    hypothesis_index = {speaker: index for index, speaker in enumerate(hypothesis_speakers)}
    reference_index = {speaker: index for index, speaker in enumerate(reference_speakers)}
    for reference_speaker, hypothesis_speaker in zip(
        reference_frames, hypothesis_frames, strict=True
    ):
        if reference_speaker is not None and hypothesis_speaker is not None:
            overlap[
                hypothesis_index[hypothesis_speaker], reference_index[reference_speaker]
            ] += 1
    rows, columns = linear_sum_assignment(-overlap)
    return {
        hypothesis_speakers[row]: reference_speakers[column]
        for row, column in zip(rows, columns, strict=True)
    }


def _texts_by_speaker(segments: list[dict[str, Any]]) -> dict[str, list[str]]:
    result: dict[str, list[str]] = defaultdict(list)
    for segment in sorted(segments, key=_segment_sort_key):
        result[str(segment.get("speaker", "SPK_0"))].append(
            str(segment.get("text", ""))
        )
    return result


def _segment_sort_key(segment: dict[str, Any]) -> tuple[int, int]:
    return int(segment.get("start_ms", 0)), int(segment.get("end_ms", 0))
