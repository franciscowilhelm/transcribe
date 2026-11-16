import pytest

from cohere_engine import Suspect, speaker_spans, spread_words, suspect_reason
from diarization import Interval


def test_spread_words_covers_span_in_proportion_to_length():
    words = spread_words("Hoi mitenand", 10.0, 12.0)

    assert [w for w, _, _ in words] == ["Hoi", "mitenand"]
    assert words[0][1] == 10.0
    assert words[-1][2] == pytest.approx(12.0)
    # "Hoi" (4 units incl. space) gets 4/13 of the span.
    assert words[0][2] == pytest.approx(10.0 + 2.0 * 4 / 13)
    assert spread_words("", 0.0, 1.0) == []


def test_speaker_spans_merge_breaths_pad_and_drop_slivers():
    intervals = [
        Interval(1.0, 3.0, "SPEAKER_00"),
        Interval(3.5, 5.0, "SPEAKER_00"),  # 0.5 s breath: merged into one span
        Interval(5.05, 5.1, "SPEAKER_01"),  # boxed in by neighbours, < 0.2 s: dropped
        Interval(5.15, 7.0, "SPEAKER_00"),
        Interval(9.0, 10.0, "SPEAKER_01"),
    ]

    spans = speaker_spans(intervals, max_gap=1.0, padding=0.15, min_seconds=0.2)

    assert [speaker for _, _, speaker in spans] == ["SPEAKER_00", "SPEAKER_00", "SPEAKER_01"]
    # Padded, but never past the neighbouring interval.
    assert spans[0][:2] == pytest.approx((0.85, 5.05))
    assert spans[1][:2] == pytest.approx((5.1, 7.15))
    assert spans[2][:2] == pytest.approx((8.85, 10.15))


def test_suspect_reason_passes_ordinary_speech():
    sentence = "Ich habe von 2000 bis 2004 eine Lehre als Elektroniker gemacht."
    assert suspect_reason(sentence, 5.0) is None
    # A few words on a very short turn are not flagged for their rate.
    assert suspect_reason("Ja, genau.", 0.3) is None
    assert suspect_reason("", 2.0) is None


def test_suspect_reason_flags_loops_overlong_text_and_truncation():
    assert "repetitive" in suspect_reason("und dann " * 60, 30.0)
    assert "too much text" in suspect_reason(
        "Vielen Dank fürs Zuschauen und bis zum nächsten Mal.", 0.5
    )
    assert "token limit" in suspect_reason("Ein ganz normaler Satz.", 5.0, truncated=True)


def test_suspect_warnings_name_the_time_range():
    from transcribe import suspect_warnings

    lines = suspect_warnings([Suspect(723.4, 758.0, "repetitive text", "und dann")])

    assert lines == ["check 00:12:03-00:12:38: repetitive text"]
