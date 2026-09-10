"""Standalone Apple Silicon speech-to-text tools."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .engine import QwenTranscriber
    from .models import Segment, Transcript

__all__ = ["QwenTranscriber", "Segment", "Transcript"]


def __getattr__(name: str) -> Any:
    if name == "QwenTranscriber":
        from .engine import QwenTranscriber

        return QwenTranscriber
    if name in {"Segment", "Transcript"}:
        from .models import Segment, Transcript

        return {"Segment": Segment, "Transcript": Transcript}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
