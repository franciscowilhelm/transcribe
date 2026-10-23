from extract_speaker import count_words, extract_parts
from transcript_to_docx import build_document, parse_transcript

SAMPLE = """\
[00:00:01.000 --> 00:00:05.000] SPEAKER_00 (Interviewerin): Wie war das mit Herrn Wyss?

[00:00:06.000 --> 00:00:20.000] SPEAKER_01 (Befragter): Der Wyss war Rektor in Wald.

[00:00:21.000 --> 00:00:22.000] SPEAKER_00 (Interviewerin): Mhm.

[00:00:23.000 --> 00:00:24.000] SPEAKER_00 (Interviewerin): Ja, genau.

[00:00:25.000 --> 00:00:30.000] SPEAKER_00 (Interviewerin): Und wie ging es weiter?
"""


def write_docx(tmp_path, timestamps=True):
    path = tmp_path / "interview.docx"
    build_document(parse_transcript(SAMPLE), "interview", {}, timestamps).save(path)
    return path


def test_count_words_keeps_hyphenated_words_together():
    assert count_words("Ähm, eine Excel-Tabelle.") == 3
    assert count_words("Mhm. – Ja.") == 2


def test_extract_parts_keeps_only_turns_of_three_words_or_more(tmp_path):
    parts = extract_parts(write_docx(tmp_path), "interviewerin", 3)
    assert [(part.time, part.text) for part in parts] == [
        ("00:01", "Wie war das mit Herrn Wyss?"),
        ("00:25", "Und wie ging es weiter?"),
    ]
    assert parts[0].file == "interview.docx"


def test_extract_parts_without_timestamps(tmp_path):
    parts = extract_parts(write_docx(tmp_path, timestamps=False), "Befragter", 3)
    assert [(part.time, part.text) for part in parts] == [("", "Der Wyss war Rektor in Wald.")]
