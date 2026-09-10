from __future__ import annotations

import os
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .config import RuntimeConfig, resolve_device
from .models import Segment, Transcript
from .speech import (
    SAMPLE_RATE,
    AudioChunk,
    FunASRSpeechProcessor,
    assign_speakers,
    group_segments,
    merge_vad_spans,
)


os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


class QwenTranscriber:
    def __init__(
        self,
        config: RuntimeConfig | None = None,
        *,
        timestamps: bool = False,
        vad: bool = True,
        diarization: bool = False,
    ) -> None:
        self.config = config or RuntimeConfig.from_env()
        self.timestamps = timestamps or diarization
        self.vad = vad
        self.diarization = diarization
        self._model: Any = None
        self._device: str | None = None
        self._speech: FunASRSpeechProcessor | None = None

    @property
    def device(self) -> str:
        if self._device is None:
            import torch

            self._device = resolve_device(self.config.device, torch)
        return self._device

    def load(self) -> None:
        if self._model is not None:
            return

        import torch
        from qwen_asr import Qwen3ASRModel

        dtype = torch.float16 if self.device == "mps" else torch.float32
        kwargs: dict[str, Any] = {
            "dtype": dtype,
            "device_map": self.device,
            "max_inference_batch_size": self.config.max_batch_size,
            "max_new_tokens": self.config.max_new_tokens,
        }
        if self.timestamps:
            kwargs["forced_aligner"] = self.config.aligner
            kwargs["forced_aligner_kwargs"] = {
                "dtype": dtype,
                "device_map": self.device,
            }
        self._model = Qwen3ASRModel.from_pretrained(self.config.model, **kwargs)

    def transcribe(self, source: str | Path, *, language: str | None = None) -> Transcript:
        source_path = Path(source).expanduser().resolve()
        if not source_path.is_file():
            raise FileNotFoundError(source_path)

        self.load()
        with _model_audio_path(source_path) as model_audio_path:
            samples = _load_samples(model_audio_path)
            if self.vad or self.diarization:
                speech = self._speech_processor()
                spans = speech.vad_spans(samples)
            else:
                spans = []

            if self.vad:
                chunks = merge_vad_spans(
                    spans,
                    samples,
                    target_chunk_ms=self.config.target_chunk_ms,
                    max_chunk_ms=self.config.max_chunk_ms,
                    max_gap_ms=self.config.max_gap_ms,
                    overlap_ms=self.config.chunk_overlap_ms,
                )
                text, segments, detected_language = self._transcribe_chunks(chunks, language)
            else:
                results = self._model.transcribe(
                    audio=(samples, SAMPLE_RATE),
                    language=language,
                    return_time_stamps=self.timestamps,
                )
                if not results:
                    raise RuntimeError("Qwen3-ASR returned no transcription")
                result = results[0]
                text = str(getattr(result, "text", "") or "").strip()
                detected_language = str(getattr(result, "language", "") or language or "unknown")
                segments = _segments_from_alignment(getattr(result, "time_stamps", None))

            if self.diarization:
                turns = self._speech_processor().diarize(
                    samples,
                    spans,
                    num_speakers=self.config.num_speakers,
                )
                segments = assign_speakers(segments, turns)
            segments = group_segments(segments)

        return Transcript(
            source=str(source_path),
            language=detected_language,
            text=text,
            duration_ms=round(len(samples) / SAMPLE_RATE * 1000),
            segments=segments,
        )

    def _speech_processor(self) -> FunASRSpeechProcessor:
        if self._speech is None:
            self._speech = FunASRSpeechProcessor(
                vad_model=self.config.vad_model,
                speaker_model=self.config.speaker_model,
                device=self.config.speech_device,
                speaker_merge_threshold=self.config.speaker_merge_threshold,
            )
        return self._speech

    def _transcribe_chunks(
        self, chunks: list[AudioChunk], language: str | None
    ) -> tuple[str, list[Segment], str]:
        combined_text = ""
        segments: list[Segment] = []
        detected_language = language or "unknown"
        for chunk in chunks:
            results = self._model.transcribe(
                audio=(chunk.samples, SAMPLE_RATE),
                language=language,
                return_time_stamps=self.timestamps,
            )
            if not results:
                continue
            result = results[0]
            chunk_text = str(getattr(result, "text", "") or "").strip()
            if chunk_text:
                combined_text = _merge_overlapping_text(combined_text, chunk_text)
            detected_language = str(
                getattr(result, "language", "") or detected_language
            )
            aligned = _segments_from_alignment(
                getattr(result, "time_stamps", None),
                offset_ms=chunk.start_ms,
                min_start_ms=chunk.content_start_ms,
                max_end_ms=chunk.end_ms,
            )
            if aligned:
                segments.extend(aligned)
            elif chunk_text:
                segments.append(
                    Segment(
                        text=chunk_text,
                        start_ms=chunk.content_start_ms,
                        end_ms=chunk.end_ms,
                    )
                )
        if not combined_text:
            raise RuntimeError("Qwen3-ASR returned no transcription")
        return combined_text, segments, detected_language


def _segments_from_alignment(
    alignment: Any,
    *,
    offset_ms: int = 0,
    min_start_ms: int | None = None,
    max_end_ms: int | None = None,
) -> list[Segment]:
    if alignment is None:
        return []
    items = getattr(alignment, "items", alignment)
    segments: list[Segment] = []
    for item in items:
        text = str(getattr(item, "text", "") or "").strip()
        if not text:
            continue
        start = float(getattr(item, "start_time", 0) or 0)
        end = float(getattr(item, "end_time", start) or start)
        start_ms = max(offset_ms, offset_ms + round(start * 1000))
        end_ms = max(start_ms, offset_ms + round(end * 1000))
        if max_end_ms is not None:
            start_ms = min(start_ms, max_end_ms)
            end_ms = min(end_ms, max_end_ms)
        if min_start_ms is not None and (start_ms + end_ms) // 2 < min_start_ms:
            continue
        if end_ms > start_ms:
            segments.append(Segment(text=text, start_ms=start_ms, end_ms=end_ms))
    return segments


def _merge_overlapping_text(existing: str, incoming: str, *, limit: int = 40) -> str:
    if not existing:
        return incoming.strip()
    if not incoming:
        return existing.strip()

    existing_words = existing.split()
    incoming_words = incoming.split()
    max_overlap = min(limit, len(existing_words), len(incoming_words))
    overlap = 0
    for size in range(max_overlap, 0, -1):
        if existing_words[-size:] == incoming_words[:size]:
            overlap = size
            break
    return " ".join(existing_words + incoming_words[overlap:])


def _probe_duration_ms(source: Path) -> int | None:
    try:
        completed = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(source),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return round(float(completed.stdout.strip()) * 1000)
    except (FileNotFoundError, ValueError, subprocess.SubprocessError):
        return None


def _load_samples(source: Path):
    import numpy as np
    import soundfile

    samples, sample_rate = soundfile.read(source, dtype="float32", always_2d=False)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        raise RuntimeError(
            f"normalized audio must be {SAMPLE_RATE}Hz, got {sample_rate}Hz"
        )
    return np.asarray(samples, dtype=np.float32)


@contextmanager
def _model_audio_path(source: Path) -> Iterator[Path]:
    if source.suffix.lower() in {".wav", ".flac", ".ogg"}:
        yield source
        return

    with tempfile.TemporaryDirectory(prefix="mac-stt-") as temporary_dir:
        normalized = Path(temporary_dir) / "input.wav"
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(source),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "pcm_s16le",
                    str(normalized),
                ],
                check=True,
                timeout=1800,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("ffmpeg is required to decode this media format") from exc
        except subprocess.SubprocessError as exc:
            raise RuntimeError(f"failed to decode media with ffmpeg: {source}") from exc
        yield normalized
