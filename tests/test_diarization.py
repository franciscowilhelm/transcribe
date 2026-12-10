import pytest

import numpy as np

import diarization
from diarization import (
    Interval,
    Turn,
    Word,
    assign_speakers,
    canonicalize_speakers,
    choose_diarization_device,
    format_timestamp,
    merge_turns,
    parse_speaker_names,
    probability_intervals,
    render_srt,
    render_vtt,
)
from granite_engine import granite_timestamped_words
from hf_transcribe import tokens_to_words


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
    # Outside every turn: takes the nearest labelled word's speaker.
    assert words[3].speaker == "SPEAKER_01"
    assert words[3].inferred_speaker is True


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

    assert words == [
        ("Grüezi", 240.0, 240.35),
        ("mitenand", 240.35, 240.82),
    ]


class FakeTokenizer:
    all_special_ids = [99]
    pieces = {1: " Hallo", 2: ",", 3: " Welt", 4: "!", 99: ""}

    def decode(self, token_ids, **_kwargs):
        return "".join(self.pieces[token_id] for token_id in token_ids)


def test_tokens_to_words_groups_bpe_tokens_and_offsets_timestamps():
    words = tokens_to_words(
        FakeTokenizer(), [99, 1, 2, 3, 4], [0.0, 0.2, 0.5, 0.8, 1.0], 30.0, 32.0
    )

    assert words == [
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


def test_render_vtt_uses_voice_tags():
    words = [Word(0, "Hoi.", 0.0, 0.5, "SPEAKER_01")]
    turn = Turn(0, 0.0, 0.5, "SPEAKER_01", None, "Hoi.", [0], False)

    assert render_vtt([turn], words) == (
        "WEBVTT\n\n00:00:00.000 --> 00:00:00.500\n<v SPEAKER_01>Hoi.\n"
    )


def test_diarization_device_maps_transcribe_devices():
    assert choose_diarization_device("mps") == "mps"
    assert choose_diarization_device("metal") == "mps"
    assert choose_diarization_device("cpu") == "cpu"


def test_diarization_device_can_use_xpu(monkeypatch):
    monkeypatch.setattr(diarization, "xpu_available", lambda: True)
    monkeypatch.setattr(diarization.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(diarization, "warn_if_cuda_torch_missing", lambda: None)
    assert choose_diarization_device("auto") == "xpu"
    assert choose_diarization_device("xpu") == "xpu"


def test_assign_speakers_ignores_trailing_pause_before_a_reply():
    # "starten?" is aligned at 63.10 but its end runs to the next word at 64.64,
    # across the pause into the other speaker's turn.
    words = [Word(0, "starten?", 63.10, 64.64), Word(1, "Nein,", 64.64, 65.0)]
    exclusive = [Interval(61.0, 63.3, "SPEAKER_00"), Interval(64.24, 64.8, "SPEAKER_01")]

    assign_speakers(words, exclusive, exclusive)

    assert [word.speaker for word in words] == ["SPEAKER_00", "SPEAKER_01"]


def test_assign_speakers_places_zero_length_words_inside_a_turn():
    words = [Word(0, "eigene", 24.34, 24.34)]

    assign_speakers(words, [Interval(21.78, 29.6, "SPEAKER_00")], [])

    assert words[0].speaker == "SPEAKER_00"


def test_assign_speakers_falls_back_to_full_span_for_chunk_start_words():
    # Alignment pins a chunk's first word to the chunk start; speech starts at 3.0.
    words = [Word(0, "Bevor", 0.0, 3.52), Word(1, "wir", 3.52, 3.7)]

    assign_speakers(words, [Interval(3.0, 10.0, "SPEAKER_00")], [])

    assert [word.speaker for word in words] == ["SPEAKER_00", "SPEAKER_00"]
    assert words[0].inferred_speaker is False


def test_warns_when_nvidia_gpu_but_cpu_torch(monkeypatch, capsys):
    import hf_transcribe

    monkeypatch.setattr(hf_transcribe.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(hf_transcribe.shutil, "which", lambda name: "nvidia-smi")
    assert choose_diarization_device("auto") in {"cpu", "mps", "xpu"}
    out = capsys.readouterr().out
    assert "has no CUDA" in out and "uv sync" in out
    if hf_transcribe.sys.platform == "win32":
        assert "--extra cuda" in out


def test_no_warning_without_nvidia_gpu(monkeypatch, capsys):
    import hf_transcribe

    monkeypatch.setattr(hf_transcribe.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(hf_transcribe.shutil, "which", lambda name: None)
    choose_diarization_device("auto")
    assert capsys.readouterr().out == ""


def spans(intervals):
    return [(round(i.start, 2), round(i.end, 2), i.speaker) for i in intervals]


def test_probability_intervals_split_overlap_by_the_more_probable_speaker():
    # 10 frames of 0.1 s: slot 0 speaks in frames 0-5, slot 2 in frames 4-9
    probabilities = np.zeros((10, 4))
    probabilities[0:6, 0] = [0.9, 0.9, 0.9, 0.9, 0.8, 0.6]
    probabilities[4:10, 2] = [0.7, 0.9, 0.9, 0.9, 0.9, 0.9]

    exclusive, regular = probability_intervals(probabilities, 0.1)

    assert spans(regular) == [(0.0, 0.6, "SLOT_0"), (0.4, 1.0, "SLOT_2")]
    assert spans(exclusive) == [(0.0, 0.5, "SLOT_0"), (0.5, 1.0, "SLOT_2")]


def test_probability_intervals_leave_silence_out_and_keep_the_longest_speakers():
    probabilities = np.zeros((12, 3))
    probabilities[0:4, 1] = 0.9
    probabilities[6:11, 0] = 0.9
    probabilities[11:12, 2] = 0.9  # a blip in a third slot

    exclusive, _ = probability_intervals(probabilities, 0.1, num_speakers=2)
    assert spans(exclusive) == [(0.0, 0.4, "SLOT_1"), (0.6, 1.1, "SLOT_0")]

    exclusive, _ = probability_intervals(probabilities, 0.1)
    assert [i.speaker for i in exclusive] == ["SLOT_1", "SLOT_0", "SLOT_2"]

    assert probability_intervals(np.zeros((0, 3)), 0.1) == ([], [])


def test_run_diarization_dispatches_and_renames_speakers(monkeypatch):
    found = ([Interval(1.0, 2.0, "SLOT_3"), Interval(0.0, 1.0, "SLOT_5")], [])
    monkeypatch.setattr(diarization, "run_nemotron", lambda audio, speakers, device: found)

    exclusive, _ = diarization.run_diarization(np.zeros(16), 2, "cpu", "nemotron")

    assert [i.speaker for i in sorted(exclusive, key=lambda i: i.start)] == [
        "SPEAKER_00", "SPEAKER_01",
    ]
    with pytest.raises(ValueError):
        diarization.run_diarization(np.zeros(16), 2, "cpu", "other")
