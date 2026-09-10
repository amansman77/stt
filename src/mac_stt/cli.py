from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from .config import RuntimeConfig
from .engine import QwenTranscriber


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mac-stt")
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser("doctor", help="Check the local Apple Silicon runtime")
    doctor.set_defaults(handler=_doctor)

    transcribe = subparsers.add_parser("transcribe", help="Transcribe one audio or video file")
    transcribe.add_argument("source", type=Path)
    transcribe.add_argument("--model", default=None)
    transcribe.add_argument("--aligner", default=None)
    transcribe.add_argument("--device", choices=("auto", "mps", "cpu"), default=None)
    transcribe.add_argument("--language", default=None)
    transcribe.add_argument("--timestamps", action="store_true")
    transcribe.add_argument(
        "--vad", action=argparse.BooleanOptionalAction, default=True
    )
    transcribe.add_argument("--diarization", action="store_true")
    transcribe.add_argument("--target-chunk-ms", type=_positive_int, default=None)
    transcribe.add_argument("--max-chunk-ms", type=_positive_int, default=None)
    transcribe.add_argument("--max-gap-ms", type=_non_negative_int, default=None)
    transcribe.add_argument("--chunk-overlap-ms", type=_non_negative_int, default=None)
    transcribe.add_argument("--num-speakers", type=_positive_int, default=None)
    transcribe.add_argument("--speaker-threshold", type=_probability, default=None)
    transcribe.add_argument("--format", choices=("json", "markdown", "srt", "vtt"), default="json")
    transcribe.add_argument("--output", type=Path)
    transcribe.set_defaults(handler=_transcribe)

    evaluate = subparsers.add_parser(
        "evaluate", help="Compare transcript JSON files using CER and diarization metrics"
    )
    evaluate.add_argument("reference", type=Path)
    evaluate.add_argument("hypothesis", type=Path)
    evaluate.add_argument("--frame-ms", type=_positive_int, default=100)
    evaluate.add_argument("--output", type=Path)
    evaluate.set_defaults(handler=_evaluate)
    return parser


def _doctor(_args: argparse.Namespace) -> int:
    report: dict[str, object] = {
        "python": sys.version.split()[0],
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
    }
    try:
        import torch

        report["torch"] = torch.__version__
        report["mps_built"] = torch.backends.mps.is_built()
        report["mps_available"] = torch.backends.mps.is_available()
    except Exception as exc:
        report["torch_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import qwen_asr

        report["qwen_asr"] = getattr(qwen_asr, "__version__", "installed")
    except Exception as exc:
        report["qwen_asr_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import funasr
        import torchaudio

        report["funasr"] = getattr(funasr, "__version__", "installed")
        report["torchaudio"] = torchaudio.__version__
    except Exception as exc:
        report["speech_stack_error"] = f"{type(exc).__name__}: {exc}"
    print(json.dumps(report, ensure_ascii=False, indent=2))
    healthy = (
        report.get("mps_available")
        and "qwen_asr_error" not in report
        and "speech_stack_error" not in report
    )
    return 0 if healthy else 1


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return parsed


def _probability(value: str) -> float:
    parsed = float(value)
    if not 0 < parsed < 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return parsed


def _transcribe(args: argparse.Namespace) -> int:
    defaults = RuntimeConfig.from_env()
    config = RuntimeConfig(
        model=args.model or defaults.model,
        aligner=args.aligner or defaults.aligner,
        device=args.device or defaults.device,
        max_batch_size=defaults.max_batch_size,
        max_new_tokens=defaults.max_new_tokens,
        vad_model=defaults.vad_model,
        speaker_model=defaults.speaker_model,
        speech_device=defaults.speech_device,
        target_chunk_ms=args.target_chunk_ms or defaults.target_chunk_ms,
        max_chunk_ms=args.max_chunk_ms or defaults.max_chunk_ms,
        max_gap_ms=(
            defaults.max_gap_ms if args.max_gap_ms is None else args.max_gap_ms
        ),
        chunk_overlap_ms=(
            defaults.chunk_overlap_ms
            if args.chunk_overlap_ms is None
            else args.chunk_overlap_ms
        ),
        speaker_merge_threshold=(
            args.speaker_threshold or defaults.speaker_merge_threshold
        ),
        num_speakers=args.num_speakers or defaults.num_speakers,
    )
    transcript = QwenTranscriber(
        config,
        timestamps=args.timestamps,
        vad=args.vad,
        diarization=args.diarization,
    ).transcribe(
        args.source,
        language=args.language,
    )
    output = {
        "json": transcript.to_json,
        "markdown": transcript.to_markdown,
        "srt": transcript.to_srt,
        "vtt": transcript.to_vtt,
    }[args.format]()
    if args.output:
        args.output.expanduser().write_text(output, encoding="utf-8")
    else:
        print(output, end="")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from .evaluation import evaluate_files

    output = json.dumps(
        evaluate_files(args.reference, args.hypothesis, frame_ms=args.frame_ms),
        ensure_ascii=False,
        indent=2,
    ) + "\n"
    if args.output:
        args.output.expanduser().write_text(output, encoding="utf-8")
    else:
        print(output, end="")
    return 0


def main() -> None:
    args = _parser().parse_args()
    raise SystemExit(args.handler(args))


if __name__ == "__main__":
    main()
