from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import Any

import numpy as np

from .models import Segment


SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class TimeSpan:
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class AudioChunk:
    start_ms: int
    end_ms: int
    content_start_ms: int
    samples: np.ndarray


class FunASRSpeechProcessor:
    def __init__(
        self,
        *,
        vad_model: str,
        speaker_model: str,
        device: str = "cpu",
        speaker_merge_threshold: float = 0.78,
    ) -> None:
        self.vad_model_name = vad_model
        self.speaker_model_name = speaker_model
        self.device = device
        self.speaker_merge_threshold = speaker_merge_threshold
        self._vad: Any = None
        self._speaker: Any = None
        self._cluster: Any = None
        self._load_lock = Lock()

    def vad_spans(self, samples: np.ndarray) -> list[TimeSpan]:
        vad = self._get_vad()
        result = vad.generate(input=samples, fs=SAMPLE_RATE)
        values = result[0].get("value", []) if result else []
        duration_ms = round(len(samples) / SAMPLE_RATE * 1000)
        spans = [
            TimeSpan(
                start_ms=min(duration_ms, max(0, int(start))),
                end_ms=min(duration_ms, max(0, int(end))),
            )
            for start, end in values
            if int(end) > int(start)
        ]
        if not spans:
            raise RuntimeError("FunASR VAD detected no speech")
        return spans

    def diarize(
        self,
        samples: np.ndarray,
        spans: list[TimeSpan],
        *,
        num_speakers: int | None = None,
    ) -> list[tuple[int, int, int]]:
        import torch
        from funasr.models.campplus.utils import postprocess, sv_chunk

        speaker, cluster = self._get_speaker_components()
        inputs = [
            [
                span.start_ms / 1000.0,
                span.end_ms / 1000.0,
                samples[int(span.start_ms * 16) : int(span.end_ms * 16)],
            ]
            for span in spans
        ]
        chunks = sv_chunk(inputs, fs=SAMPLE_RATE)
        if not chunks:
            return [(span.start_ms, span.end_ms, 0) for span in spans]

        results = speaker.generate(
            input=[chunk[2] for chunk in chunks],
            cache={},
            is_final=True,
            batch_size=64,
        )
        embeddings = torch.cat(
            [item["spk_embedding"] for item in results], dim=0
        )
        labels = cluster(embeddings.cpu(), oracle_num=num_speakers)
        if not isinstance(labels, np.ndarray):
            labels = np.asarray(labels)
        turns = postprocess(
            sorted(chunks, key=lambda chunk: chunk[0]),
            None,
            labels,
            embeddings.detach().cpu().numpy(),
        )
        return [
            (round(start * 1000), round(end * 1000), int(speaker_id))
            for start, end, speaker_id in turns
        ]

    def _get_vad(self) -> Any:
        if self._vad is not None:
            return self._vad
        with self._load_lock:
            if self._vad is None:
                from funasr import AutoModel

                self._vad = AutoModel(
                    model=self.vad_model_name,
                    device=self.device,
                    disable_update=True,
                    disable_pbar=True,
                )
        return self._vad

    def _get_speaker_components(self) -> tuple[Any, Any]:
        if self._speaker is not None and self._cluster is not None:
            return self._speaker, self._cluster
        with self._load_lock:
            if self._speaker is None or self._cluster is None:
                from funasr import AutoModel
                from funasr.models.campplus.cluster_backend import ClusterBackend

                self._speaker = AutoModel(
                    model=self.speaker_model_name,
                    device=self.device,
                    disable_update=True,
                    disable_pbar=True,
                )
                self._cluster = ClusterBackend(
                    merge_thr=self.speaker_merge_threshold
                ).to(self.device)
        return self._speaker, self._cluster


def merge_vad_spans(
    spans: list[TimeSpan],
    samples: np.ndarray,
    *,
    target_chunk_ms: int,
    max_chunk_ms: int,
    max_gap_ms: int,
    overlap_ms: int,
) -> list[AudioChunk]:
    if not spans:
        return []

    raw_chunks: list[tuple[int, int]] = []

    def append_raw(start_ms: int, end_ms: int) -> None:
        if end_ms <= start_ms:
            return
        raw_chunks.append((start_ms, end_ms))

    chunk_start: int | None = None
    chunk_end: int | None = None
    for span in sorted(spans, key=lambda value: (value.start_ms, value.end_ms)):
        segment_start = span.start_ms
        while segment_start < span.end_ms:
            segment_end = min(span.end_ms, segment_start + max_chunk_ms)
            if chunk_start is None:
                chunk_start = segment_start
                chunk_end = segment_end
            elif (
                segment_start - (chunk_end or segment_start) <= max_gap_ms
                and segment_end - chunk_start <= max_chunk_ms
                and (chunk_end or chunk_start) - chunk_start < target_chunk_ms
            ):
                chunk_end = max(chunk_end or segment_end, segment_end)
            else:
                append_raw(chunk_start, chunk_end or chunk_start)
                chunk_start = segment_start
                chunk_end = segment_end

            segment_start = segment_end
            if segment_start < span.end_ms:
                append_raw(chunk_start, chunk_end or chunk_start)
                chunk_start = None
                chunk_end = None
            elif chunk_start is not None and chunk_end - chunk_start >= target_chunk_ms:
                append_raw(chunk_start, chunk_end)
                chunk_start = None
                chunk_end = None

    if chunk_start is not None and chunk_end is not None:
        append_raw(chunk_start, chunk_end)

    chunks: list[AudioChunk] = []
    for index, (content_start_ms, end_ms) in enumerate(raw_chunks):
        start_ms = content_start_ms
        if index > 0 and content_start_ms - raw_chunks[index - 1][1] <= max_gap_ms:
            start_ms = max(raw_chunks[index - 1][0], content_start_ms - overlap_ms)
        chunks.append(
            AudioChunk(
                start_ms=start_ms,
                end_ms=end_ms,
                content_start_ms=content_start_ms,
                samples=samples[int(start_ms * 16) : int(end_ms * 16)],
            )
        )
    return chunks


def assign_speakers(
    segments: list[Segment], turns: list[tuple[int, int, int]]
) -> list[Segment]:
    return [
        Segment(
            text=segment.text,
            start_ms=segment.start_ms,
            end_ms=segment.end_ms,
            speaker=f"SPK_{_speaker_for(segment.start_ms, segment.end_ms, turns)}",
        )
        for segment in segments
    ]


def group_segments(segments: list[Segment], *, max_chars: int = 500) -> list[Segment]:
    grouped: list[Segment] = []
    for segment in segments:
        if not grouped:
            grouped.append(segment)
            continue
        previous = grouped[-1]
        can_merge = (
            previous.speaker == segment.speaker
            and segment.start_ms - previous.end_ms <= 1500
            and len(previous.text) + len(segment.text) + 1 <= max_chars
            and not previous.text.rstrip().endswith((".", "?", "!", "다.", "요."))
        )
        if can_merge:
            grouped[-1] = Segment(
                text=f"{previous.text} {segment.text}".strip(),
                start_ms=previous.start_ms,
                end_ms=segment.end_ms,
                speaker=previous.speaker,
            )
        else:
            grouped.append(segment)
    return grouped


def _speaker_for(
    start_ms: int, end_ms: int, turns: list[tuple[int, int, int]]
) -> int:
    best_speaker = 0
    best_overlap = -1
    midpoint = (start_ms + end_ms) // 2
    best_distance = 2**63 - 1
    for turn_start, turn_end, speaker in turns:
        overlap = max(0, min(end_ms, turn_end) - max(start_ms, turn_start))
        distance = 0
        if midpoint < turn_start:
            distance = turn_start - midpoint
        elif midpoint > turn_end:
            distance = midpoint - turn_end
        if overlap > best_overlap or (overlap == best_overlap and distance < best_distance):
            best_overlap = overlap
            best_distance = distance
            best_speaker = speaker
    return best_speaker
