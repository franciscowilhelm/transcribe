import pytest

from diarized_transcribe import (
    Interval,
    Turn,
    Word,
    assign_speakers,
    canonicalize_speakers,
    choose_diarization_device,
    format_timestamp,
    granite_timestamped_words,
    hf_tokens_to_words,
    merge_turns,
    parse_speaker_names,
    render_srt,
)


def test_canonicalize_speakers_orders_labels_by_first_appearance():
    exclusive = [Interval(2.0, 3.0, "B"), Interval(0.0, 1.0, "A")]
    regular = [Interval(0.0, 1.0, "A"), Interval(2.0, 3.0, "B")]

    renamed_exclusive, renamed_regular, mapping = canonicalize_speakers(
        exclusive, regular
    )

    assert mapping == {"A": "SPEAKER_00", "B": "SPEAKER_01"}
    assert [item.speaker for item in renamed_exclusive] == [
        "SPEAKER_01",
        "SPEAKER_00",
    ]
    assert [item.speaker for item in renamed_regular] == [
        "SPEAKER_00",
        "SPEAKER_01",
    ]


def test_assign_speakers_uses_overlap_nearest_fallback_and_overlap_metadata():
    words = [
        Word(0, "Hallo", 0.1, 0.5),
        Word(1, "ja", 0.95, 1.05),
        Word(2, "später", 2.05, 2.2),
        Word(3, "weg", 4.0, 4.2),
    ]
    exclusive = [
        Interval(0.0, 1.0, "SPEAKER_00"),
        Interval(1.0, 2.0, "SPEAKER_01"),
    ]
    regular = [
        Interval(0.0, 1.1, "SPEAKER_00"),
        Interval(0.9, 2.0, "SPEAKER_01"),
    ]

    assign_speakers(
        words,
        exclusive,
        regular,
        {"SPEAKER_00": "Anna"},
        nearest_tolerance=0.25,
    )

    assert words[0].speaker == "SPEAKER_00"
    assert words[0].speaker_name == "Anna"
    assert words[1].speaker == "SPEAKER_00"
    assert words[1].overlap is True
    assert words[1].alternate_speakers == ["SPEAKER_01"]
    assert words[2].speaker == "SPEAKER_01"
    assert words[3].speaker == "UNKNOWN"


def test_assign_speakers_breaks_equidistant_nearest_interval_ties():
    words = [Word(0, "zwischen", 1.45, 1.55)]
    exclusive = [
        Interval(0.0, 1.0, "SPEAKER_00"),
        Interval(2.0, 3.0, "SPEAKER_01"),
    ]

    assign_speakers(words, exclusive, [], nearest_tolerance=0.5)

    assert words[0].speaker == "SPEAKER_00"


def test_merge_turns_splits_on_speaker_and_long_gap():
    words = [
        Word(0, "Eins", 0.0, 0.3, "SPEAKER_00"),
        Word(1, "zwei.", 0.4, 0.7, "SPEAKER_00"),
        Word(2, "Drei", 0.8, 1.1, "SPEAKER_01"),
        Word(3, "Vier", 3.0, 3.3, "SPEAKER_01"),
    ]

    turns = merge_turns(words)

    assert [turn.text for turn in turns] == ["Eins zwei.", "Drei", "Vier"]
    assert [turn.speaker for turn in turns] == [
        "SPEAKER_00",
        "SPEAKER_01",
        "SPEAKER_01",
    ]


def test_granite_timestamped_words_parses_centiseconds_and_chunk_offset():
    words = granite_timestamped_words(
        "Grüezi [T:35] mitenand [T:82]", chunk_offset=240.0, chunk_end=241.0
    )

    assert [(word.text, word.start, word.end) for word in words] == [
        ("Grüezi", 240.0, 240.35),
        ("mitenand", 240.35, 240.82),
    ]


class FakeTokenizer:
    all_special_ids = [99]
    pieces = {1: " Hallo", 2: ",", 3: " Welt", 4: "!", 99: ""}

    def decode(self, token_ids, **_kwargs):
        return "".join(self.pieces[token_id] for token_id in token_ids)


def test_hf_tokens_to_words_groups_bpe_tokens_and_offsets_timestamps():
    words = hf_tokens_to_words(
        FakeTokenizer(), [99, 1, 2, 3, 4], [0.0, 0.2, 0.5, 0.8, 1.0], 30.0, 32.0
    )

    assert [(word.text, word.start, word.end) for word in words] == [
        ("Hallo,", 30.2, 30.8),
        ("Welt!", 30.8, 32.0),
    ]


def test_render_srt_keeps_speaker_prefix_and_valid_timestamps():
    words = [
        Word(0, "Guten", 1.0, 1.3, "SPEAKER_00", "Anna"),
        Word(1, "Tag.", 1.4, 1.8, "SPEAKER_00", "Anna"),
    ]
    turn = Turn(0, 1.0, 1.8, "SPEAKER_00", "Anna", "Guten Tag.", [0, 1], False)

    result = render_srt([turn], words)

    assert "00:00:01,000 --> 00:00:01,800" in result
    assert "SPEAKER_00 (Anna): Guten Tag." in result
    assert format_timestamp(3661.234) == "01:01:01,234"


def test_parse_speaker_names():
    assert parse_speaker_names(["SPEAKER_00=Anna", "SPEAKER_01=Ben"]) == {
        "SPEAKER_00": "Anna",
        "SPEAKER_01": "Ben",
    }
    with pytest.raises(ValueError):
        parse_speaker_names(["Anna"])



def test_explicit_mps_diarization_device_is_preserved():
    assert choose_diarization_device("mps") == "mps"
