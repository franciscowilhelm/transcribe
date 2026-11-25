import pytest

from transcript_to_docx import (
    TIMESTAMP_STYLE,
    build_document,
    format_clock,
    parse_speaker_names,
    parse_transcript,
)

SAMPLE = """\
[00:00:02.986 --> 00:01:03.445] SPEAKER_00: Bevor wir anfangen.

[00:01:04.090 --> 00:01:06.552] SPEAKER_01 (Anna): Nein, alles klar.

[00:01:17.067 --> 00:01:34.175] SPEAKER_01 (Anna): Also ich bin 59.
Zweite Zeile.
"""


def test_parse_transcript_reads_turns_names_and_continuation_lines():
    turns = parse_transcript(SAMPLE)

    assert [(t.speaker, t.name) for t in turns] == [
        ("SPEAKER_00", None),
        ("SPEAKER_01", "Anna"),
        ("SPEAKER_01", "Anna"),
    ]
    assert turns[0].start == pytest.approx(2.986)
    assert turns[0].end == pytest.approx(63.445)
    assert turns[2].text == "Also ich bin 59. Zweite Zeile."


def test_parse_transcript_rejects_text_without_speaker_turns():
    with pytest.raises(ValueError, match="line 1"):
        parse_transcript("Plain transcript without speakers.")


def test_format_clock_adds_hours_only_when_needed():
    assert format_clock(77.9, with_hours=False) == "01:17"
    assert format_clock(3725.0, with_hours=True) == "1:02:05"


def test_parse_speaker_names_requires_label_and_name():
    assert parse_speaker_names(["SPEAKER_00=Interviewerin"]) == {
        "SPEAKER_00": "Interviewerin"
    }
    with pytest.raises(ValueError):
        parse_speaker_names(["SPEAKER_00"])


def test_build_document_groups_speakers_and_styles_timestamps():
    turns = parse_transcript(SAMPLE)
    document = build_document(turns, "Interview", {"SPEAKER_00": "I"}, timestamps=True)

    texts = [p.text for p in document.paragraphs]
    assert texts == [
        "Interview",
        "I",
        "00:02\u2003\u2003Bevor wir anfangen.",
        "Anna",
        "01:04\u2003\u2003Nein, alles klar.",
        "01:17\u2003\u2003Also ich bin 59. Zweite Zeile.",
    ]
    stamp, text = document.paragraphs[2].runs
    assert stamp.style.name == TIMESTAMP_STYLE
    assert text.text == "Bevor wir anfangen."


def test_build_document_without_timestamps():
    turns = parse_transcript(SAMPLE)
    document = build_document(turns, None, {}, timestamps=False)

    assert [p.text for p in document.paragraphs] == [
        "SPEAKER_00",
        "Bevor wir anfangen.",
        "Anna",
        "Nein, alles klar.",
        "Also ich bin 59. Zweite Zeile.",
    ]


def test_build_document_highlights_flagged_names(tmp_path):
    import json

    from docx.enum.text import WD_COLOR_INDEX

    from transcript_to_docx import load_flags

    turns = parse_transcript(SAMPLE)
    path = tmp_path / "sample.flags.json"
    path.write_text(json.dumps({"flags": [
        {"turn": 1, "start": 0, "end": 4, "category": "PERSON", "text": "Nein"},
    ]}), encoding="utf-8")
    document = build_document(turns, None, {}, timestamps=False, flags=load_flags(path, turns))

    assert document.paragraphs[0].text.startswith("Markiert zur Anonymisierung")
    runs = document.paragraphs[4].runs
    assert [(r.text, r.font.highlight_color) for r in runs] == [
        ("Nein", WD_COLOR_INDEX.YELLOW),
        (", alles klar.", None),
    ]


def test_load_flags_rejects_flags_from_another_transcript(tmp_path):
    import json

    from transcript_to_docx import load_flags

    path = tmp_path / "other.flags.json"
    path.write_text(json.dumps({"flags": [
        {"turn": 0, "start": 0, "end": 4, "category": "PERSON", "text": "Anna"},
    ]}), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        load_flags(path, parse_transcript(SAMPLE))


def test_suspect_stretches_are_marked_and_commented(tmp_path):
    import json

    from docx.enum.text import WD_UNDERLINE
    from transcript_to_docx import load_suspects

    turns = parse_transcript(SAMPLE)
    path = tmp_path / "a_transcript.suspects.json"
    path.write_text(json.dumps({"suspects": [
        # Text found in the turn: only that text is marked.
        {"start": 64.0, "end": 66.6, "reason": "repetitive text", "text": "alles klar."},
        # Text no longer in the transcript: the whole overlapping turn is marked.
        {"start": 80.0, "end": 90.0, "reason": "too much text", "text": "gelöscht"},
    ]}), encoding="utf-8")

    suspects = load_suspects(path, turns)
    assert suspects[1] == [(6, 17, "Mit der Aufnahme vergleichen (01:04–01:06): repetitive text")]
    assert suspects[2][0][:2] == (0, len(turns[2].text))

    document = build_document(turns, None, {}, timestamps=False, suspects=suspects)
    wavy = [
        run.text for paragraph in document.paragraphs for run in paragraph.runs
        if run.font.underline == WD_UNDERLINE.WAVY
    ]
    assert wavy == ["Mit der Aufnahme vergleichen", "alles klar.", turns[2].text]
    assert [comment.text for comment in document.comments] == [
        "Mit der Aufnahme vergleichen (01:04–01:06): repetitive text",
        "Mit der Aufnahme vergleichen (01:20–01:30): too much text",
    ]


def test_main_rebuilds_several_documents_and_leaves_suspects_unmarked(tmp_path, monkeypatch):
    import json

    from docx import Document
    from docx.enum.text import WD_UNDERLINE
    import transcript_to_docx

    def write(stem):
        transcript = tmp_path / f"{stem}_transcript.txt"
        transcript.write_text(SAMPLE, encoding="utf-8")
        transcript.with_suffix(".flags.json").write_text(json.dumps({"flags": [
            {"turn": 1, "start": 0, "end": 4, "category": "PERSON", "text": "Nein"},
        ]}), encoding="utf-8")
        transcript.with_suffix(".suspects.json").write_text(json.dumps({"suspects": [
            {"start": 64.0, "end": 66.6, "reason": "very short turn", "text": "alles klar."},
        ]}), encoding="utf-8")
        return transcript

    transcripts = [write("a"), write("b")]

    def runs(argv):
        monkeypatch.setattr("sys.argv", ["transcript_to_docx.py", *map(str, argv)])
        assert transcript_to_docx.main() == 0
        return [
            [run for paragraph in Document(str(path.with_suffix(".docx"))).paragraphs
             for run in paragraph.runs]
            for path in transcripts
        ]

    for document in runs([*transcripts, "--flags"]):
        assert any(run.text == "Nein" and run.font.highlight_color for run in document)
        assert not any(run.font.underline == WD_UNDERLINE.WAVY for run in document)

    for document in runs([*transcripts, "--flags", "--suspects"]):
        assert any(run.font.underline == WD_UNDERLINE.WAVY for run in document)
