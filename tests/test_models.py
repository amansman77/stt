from mac_stt.models import Segment, Transcript


def test_subtitle_formats() -> None:
    transcript = Transcript(
        source="sample.wav",
        language="Korean",
        text="안녕하세요",
        duration_ms=2500,
        segments=[Segment(text="안녕하세요", start_ms=1250, end_ms=2500)],
    )

    assert "00:00:01,250 --> 00:00:02,500" in transcript.to_srt()
    assert "00:00:01.250 --> 00:00:02.500" in transcript.to_vtt()
    assert "**SPK_0** [00:01–00:02] 안녕하세요" in transcript.to_markdown()
