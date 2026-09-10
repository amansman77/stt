from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Segment:
    text: str
    start_ms: int
    end_ms: int
    speaker: str = "SPK_0"


@dataclass(frozen=True)
class Transcript:
    source: str
    language: str
    text: str
    duration_ms: int | None = None
    segments: list[Segment] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    def to_markdown(self) -> str:
        if not self.segments:
            return self.text.strip() + "\n"
        return "\n\n".join(
            f"**{segment.speaker}** [{_clock(segment.start_ms)}–{_clock(segment.end_ms)}] "
            f"{segment.text}"
            for segment in self.segments
        ) + "\n"

    def to_srt(self) -> str:
        return "\n\n".join(
            f"{index}\n{_subtitle_clock(segment.start_ms, ',')} --> "
            f"{_subtitle_clock(segment.end_ms, ',')}\n{segment.text}"
            for index, segment in enumerate(self._output_segments(), start=1)
        ) + "\n"

    def to_vtt(self) -> str:
        body = "\n\n".join(
            f"{_subtitle_clock(segment.start_ms, '.')} --> "
            f"{_subtitle_clock(segment.end_ms, '.')}\n{segment.text}"
            for segment in self._output_segments()
        )
        return f"WEBVTT\n\n{body}\n"

    def _output_segments(self) -> list[Segment]:
        if self.segments:
            return self.segments
        return [Segment(text=self.text, start_ms=0, end_ms=self.duration_ms or 0)]


def _clock(value_ms: int) -> str:
    total_seconds = max(0, value_ms) // 1000
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def _subtitle_clock(value_ms: int, separator: str) -> str:
    total_ms = max(0, value_ms)
    total_seconds, milliseconds = divmod(total_ms, 1000)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}{separator}{milliseconds:03d}"
