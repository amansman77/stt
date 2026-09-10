from mac_stt.evaluation import (
    character_error_rate,
    diarization_error_rate,
    evaluate_files,
    speaker_attributed_cer,
)


def test_character_error_rate_ignores_spacing_and_punctuation() -> None:
    assert character_error_rate("안녕, 하세요!", "안녕하세요") == 0


def test_diarization_matches_permuted_speaker_labels() -> None:
    reference = [
        {"text": "안녕", "start_ms": 0, "end_ms": 1000, "speaker": "A"},
        {"text": "반가워", "start_ms": 1000, "end_ms": 2000, "speaker": "B"},
    ]
    hypothesis = [
        {"text": "안녕", "start_ms": 0, "end_ms": 1000, "speaker": "SPK_1"},
        {"text": "반가워", "start_ms": 1000, "end_ms": 2000, "speaker": "SPK_0"},
    ]

    result = diarization_error_rate(reference, hypothesis, frame_ms=100)

    assert result["der"] == 0
    assert result["speaker_mapping"] == {"SPK_0": "B", "SPK_1": "A"}
    assert speaker_attributed_cer(reference, hypothesis, result["speaker_mapping"]) == 0


def test_diarization_counts_missed_speech() -> None:
    reference = [
        {"text": "안녕", "start_ms": 0, "end_ms": 1000, "speaker": "A"}
    ]

    result = diarization_error_rate(reference, [], frame_ms=100)

    assert result["der"] == 1
    assert result["miss_seconds"] == 1


def test_evaluate_files_uses_segment_text_instead_of_top_level_text(tmp_path) -> None:
    reference = tmp_path / "reference.json"
    hypothesis = tmp_path / "hypothesis.json"
    reference.write_text(
        '{"text":"수정하지 않은 텍스트","segments":['
        '{"text":"안녕하세요","start_ms":0,"end_ms":1000,"speaker":"A"}]}'
    )
    hypothesis.write_text(
        '{"text":"서로 같은 최상위 텍스트","segments":['
        '{"text":"안녕하새요","start_ms":0,"end_ms":1000,"speaker":"SPK_0"}]}'
    )

    result = evaluate_files(reference, hypothesis)

    assert result["cer"] > 0
    assert result["text_source"] == {
        "reference": "segments",
        "hypothesis": "segments",
    }
