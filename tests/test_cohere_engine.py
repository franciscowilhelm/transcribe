import pytest

import numpy as np

from cohere_engine import (
    Suspect,
    bridge_interjections,
    is_backchannel,
    mute_audio,
    place_interjections,
    speaker_spans,
    spread_words,
    suspect_reason,
    timed_words,
)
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


def test_bridge_interjections_keeps_the_talk_around_a_short_turn_in_one_piece():
    spans = [
        (0.0, 10.0, "A"),
        (10.2, 10.6, "B"),  # "Mhm."
        (10.8, 20.0, "A"),
        (20.1, 20.5, "B"),  # another one in the same talk
        (20.7, 30.0, "A"),
        (31.0, 40.0, "B"),  # a real answer
    ]

    result = bridge_interjections(spans)

    assert [(s.start, s.end, s.speaker, s.interjection) for s in result] == [
        (0.0, 30.0, "A", False),
        (10.2, 10.6, "B", True),
        (20.1, 20.5, "B", True),
        (31.0, 40.0, "B", False),
    ]
    assert result[0].mute == [(10.2, 10.6), (20.1, 20.5)]


def test_bridge_interjections_leaves_turn_changes_and_long_turns_alone():
    # A short turn that hands over to its own speaker is not an interjection
    handover = [(0.0, 5.0, "A"), (5.2, 5.8, "B"), (6.0, 9.0, "B")]
    # A turn over the length limit is a turn of its own
    answer = [(0.0, 5.0, "A"), (5.2, 6.5, "B"), (6.7, 9.0, "A")]
    # The talk resumes too late
    pause = [(0.0, 5.0, "A"), (5.2, 5.6, "B"), (9.0, 12.0, "A")]
    for spans in (handover, answer, pause):
        result = bridge_interjections(spans)
        assert [(s.start, s.end, s.speaker) for s in result] == spans
        assert not any(s.mute or s.interjection for s in result)


def test_mute_audio_silences_the_stretch_with_soft_edges():
    samples = np.ones(16000, dtype=np.float32)  # 1 s starting at 10 s
    muted = mute_audio(samples, [(10.25, 10.5)], offset=10.0)

    assert muted.dtype == np.float32
    assert np.all(muted[4000:8000] == 0.0)
    assert muted[0] == 1.0 and muted[-1] == 1.0
    assert 0.0 < muted[3950] < 1.0  # fades in the 10 ms before the stretch
    assert mute_audio(samples, [], 10.0) is samples
    assert np.all(samples == 1.0)  # the input is left untouched


def test_is_backchannel():
    assert is_backchannel("Mhm.")
    assert is_backchannel("Ja, okay, verstanden.")
    assert is_backchannel("")
    assert not is_backchannel("Tschüss.")
    assert not is_backchannel("Ist bitte nicht das.")


def test_place_interjections_moves_them_to_the_nearest_sentence_end():
    host = [(w, float(i), i + 1.0) for i, w in enumerate(
        "Das macht mehr Sinn. Ich habe die Schule, dann die Lehre gemacht".split()
    )]
    mhm = [("Mhm.", 2.5, 2.9)]  # estimated between "mehr" and "Sinn."
    ja = [("Ja.", 6.2, 6.5)]  # estimated after "die": the comma after "Schule," is nearer
    placed = place_interjections(host, [mhm, ja])
    assert " ".join(word[0] for _, word in placed) == (
        "Das macht mehr Sinn. Mhm. Ich habe die Schule, Ja. dann die Lehre gemacht"
    )
    assert [source for source, _ in placed].count(-1) == len(host)
    assert place_interjections(host, [[]]) == [(-1, w) for w in host]


def _aligned(*words, unaligned=()):
    return {
        "chunks": [{"text": w, "timestamp": (s, e)} for w, s, e in words],
        "unaligned_words": [{"text": w, "index": i} for w, i in unaligned],
    }


def test_timed_words_shifts_aligner_times_by_chunk_start():
    words = timed_words("Gut, dann.", _aligned(("Gut,", 0.05, 0.32), ("dann.", 0.57, 0.83)), 100.0, 108.0)

    assert words == [("Gut,", pytest.approx(100.05), pytest.approx(100.32)),
                     ("dann.", pytest.approx(100.57), pytest.approx(100.83))]


def test_timed_words_spreads_unaligned_words_over_their_gap():
    aligned = _aligned(("Ich", 0.0, 0.2), ("ja.", 1.0, 1.2), unaligned=[("Rychenberg", 1)])

    words = timed_words("Ich Rychenberg ja.", aligned, 0.0, 2.0)

    assert [w for w, _, _ in words] == ["Ich", "Rychenberg", "ja."]
    assert words[1][1] == pytest.approx(0.2) and words[1][2] == pytest.approx(1.0)


def test_timed_words_keeps_tokens_the_aligner_left_out():
    # A punctuation-only token has no CTC label and is missing from "chunks"
    aligned = _aligned(("Also", 0.0, 0.3), ("gut.", 0.6, 0.9))

    words = timed_words("Also – gut.", aligned, 5.0, 6.0)

    assert [w for w, _, _ in words] == ["Also", "–", "gut."]
    assert 5.3 <= words[1][1] <= words[1][2] <= 5.6


def test_timed_words_clamps_to_chunk_and_falls_back_on_mismatch():
    clamped = timed_words("Ende.", _aligned(("Ende.", 1.8, 2.4)), 0.0, 2.0)
    assert clamped == [("Ende.", pytest.approx(1.8), pytest.approx(2.0))]

    # Aligned words that are not in the text: spread over the chunk instead
    assert timed_words("eins zwei", _aligned(("drei", 0.0, 0.5)), 0.0, 1.0) == spread_words("eins zwei", 0.0, 1.0)
