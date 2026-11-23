import json
from pathlib import Path

import pytest

from transcribe import (
    Segment,
    build_parser,
    format_as_srt,
    format_as_vtt,
    format_text_with_timestamps,
    format_timestamp,
    output_path_for,
    render_output,
    words_to_segments,
)


def test_output_path_sits_next_to_input():
    assert output_path_for(Path("/media/talk.mp4"), "_transcript.txt") == Path(
        "/media/talk_transcript.txt"
    )


def test_words_to_segments_breaks_after_sentence_punctuation():
    words = [("Hallo", 0.0, 0.4), ("zusammen.", 0.5, 1.0), ("Wie", 1.1, 1.3), ("geht's?", 1.3, 1.8)]
    assert words_to_segments(words) == [
        Segment(0.0, 1.0, "Hallo zusammen."),
        Segment(1.1, 1.8, "Wie geht's?"),
    ]


def test_words_to_segments_breaks_on_pause_and_length():
    paused = words_to_segments([("eins", 0.0, 0.5), ("zwei", 2.0, 2.5)], max_gap=1.0)
    assert [s.text for s in paused] == ["eins", "zwei"]

    long = [(f"w{i}", float(i), i + 0.9) for i in range(10)]
    segments = words_to_segments(long, max_seconds=4.0)
    assert all(s.end - s.start <= 4.0 for s in segments)
    assert " ".join(s.text for s in segments) == " ".join(w for w, _, _ in long)


def test_format_timestamp_rounds_without_drifting():
    assert format_timestamp(3661.9995) == "01:01:02,000"
    assert format_timestamp(1.23, decimal=".") == "00:00:01.230"


def test_srt_and_vtt_rendering():
    segments = [Segment(0.0, 1.5, "Hallo."), Segment(1.5, 3.25, "Tschüss.")]
    assert format_as_srt(segments) == (
        "1\n00:00:00,000 --> 00:00:01,500\nHallo.\n\n"
        "2\n00:00:01,500 --> 00:00:03,250\nTschüss.\n"
    )
    assert format_as_vtt(segments).startswith("WEBVTT\n\n00:00:00.000 --> 00:00:01.500")


def test_periodic_timestamps_group_segments_by_interval():
    segments = [Segment(0, 5, "a"), Segment(20, 25, "b"), Segment(65, 70, "c")]
    assert format_text_with_timestamps(segments, 30) == (
        "[00:00]\na b\n\n[00:30]\n[01:00]\nc"
    )


def test_render_output_json_uses_seconds():
    suffix, content = render_output(
        [Segment(0.5, 1.0, "Hallo.")], "json", False, 30, "de", "some/model"
    )
    assert suffix == "_transcript.json"
    data = json.loads(content)
    assert data["text"] == "Hallo."
    assert data["segments"][0]["start"] == 0.5
    assert data["model"] == "some/model"


def test_parser_defaults_to_hf_engine_and_keeps_gpu_alias():
    args = build_parser().parse_args(["clip.mp3", "-g", "metal"])
    assert args.engine == "hf"
    assert args.device == "metal"
    assert args.model is None


def test_cpp_engine_rejects_hugging_face_model_ids(tmp_path, monkeypatch, capsys):
    clip = tmp_path / "clip.mp3"
    clip.write_bytes(b"")
    monkeypatch.setattr(
        "sys.argv", ["transcribe.py", str(clip), "-e", "cpp", "-m", "Flurin17/x"]
    )
    from transcribe import main

    with pytest.raises(SystemExit):
        main()
    assert "--engine cpp needs one of" in capsys.readouterr().err


class _FakeTokenizer:
    all_special_ids = [0]

    def __init__(self, pieces):
        self.pieces = pieces

    def decode(self, ids, **_):
        return self.pieces[ids[0]]


def test_tokens_to_words_splits_missing_space_after_sentence():
    from hf_transcribe import tokens_to_words

    tokenizer = _FakeTokenizer({1: " Technik", 2: ".", 3: "Frau", 4: " 3", 5: ".", 6: "5"})
    words = tokens_to_words(tokenizer, [1, 2, 3, 4, 5, 6], [0.0, 0.4, 0.5, 1.0, 1.1, 1.2], 10.0, 12.0)
    assert [w for w, _, _ in words] == ["Technik.", "Frau", "3.5"]
    assert words[1][1] == 10.5


def test_speakers_option_parses_counts_and_auto():
    parser = build_parser()
    assert parser.parse_args(["a.mp3", "--speakers", "3"]).speakers == 3
    assert parser.parse_args(["a.mp3", "-s", "auto"]).speakers == "auto"
    assert parser.parse_args(["a.mp3"]).speakers is None
    with pytest.raises(SystemExit):
        parser.parse_args(["a.mp3", "--speakers", "0"])


def test_speaker_names_require_speakers(tmp_path, monkeypatch, capsys):
    clip = tmp_path / "clip.mp3"
    clip.write_bytes(b"")
    monkeypatch.setattr(
        "sys.argv", ["transcribe.py", str(clip), "--speaker-name", "SPEAKER_00=Anna"]
    )
    from transcribe import main

    with pytest.raises(SystemExit):
        main()
    assert "--speaker-name needs --speakers" in capsys.readouterr().err


def test_cohere_speaker_words_bridges_interjections_and_flags_odd_ones():
    from diarization import Interval
    from transcribe import cohere_speaker_words

    class FakeTranscriber:
        def __init__(self):
            self.suspects = []
            self.calls = []

        def transcribe_span(self, audio, start, end, language, mute=()):
            self.calls.append((round(start, 2), round(end, 2), list(mute)))
            text = {0: "Ich war damals in Bern", 1: "Mhm.", 2: "Amen."}[len(self.calls) - 1]
            words = text.split()
            step = (end - start) / len(words)
            return [(w, start + i * step, start + (i + 1) * step) for i, w in enumerate(words)]

    exclusive = [
        Interval(0.0, 4.0, "SPEAKER_01"),
        Interval(4.2, 4.6, "SPEAKER_00"),  # "Mhm."
        Interval(4.8, 9.0, "SPEAKER_01"),
        Interval(9.1, 9.5, "SPEAKER_00"),  # laughter decoded as "Amen."
        Interval(9.7, 12.0, "SPEAKER_01"),
    ]
    transcriber = FakeTranscriber()
    words = cohere_speaker_words(transcriber, None, exclusive, "de", {}, bridge=True)

    # One call for the talk around the interjections, with both silenced
    assert transcriber.calls[0][:2] == (0.0, 12.15)
    assert len(transcriber.calls) == 3
    assert len(transcriber.calls[0][2]) == 2
    assert [w.id for w in words] == list(range(len(words)))
    assert [w.text for w in words if w.speaker == "SPEAKER_00"] == ["Mhm.", "Amen."]
    # Only the odd interjection is flagged
    assert [s.text for s in transcriber.suspects] == ["Amen."]


def test_cohere_speaker_words_without_bridging_flags_odd_short_turns():
    from diarization import Interval
    from transcribe import cohere_speaker_words

    class FakeTranscriber:
        suspects = []
        texts = iter(["Ich war damals in Bern", "Mhm.", "weiter so", "Amen.", "und dann"])

        def transcribe_span(self, audio, start, end, language, mute=()):
            assert not mute
            return [(w, start, end) for w in next(self.texts).split()]

    exclusive = [
        Interval(0.0, 4.0, "SPEAKER_01"),
        Interval(4.2, 4.6, "SPEAKER_00"),
        Interval(4.8, 9.0, "SPEAKER_01"),
        Interval(9.1, 9.5, "SPEAKER_00"),
        Interval(9.7, 12.0, "SPEAKER_01"),
    ]
    transcriber = FakeTranscriber()
    words = cohere_speaker_words(transcriber, None, exclusive, "de", {})

    assert [w.text for w in words] == "Ich war damals in Bern Mhm. weiter so Amen. und dann".split()
    assert [s.text for s in transcriber.suspects] == ["Amen."]
