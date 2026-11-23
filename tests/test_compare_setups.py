import json

from compare_setups import SETUPS, pair_files, score, totals, transcript_path, write_summary
from speaker_switch_eval import from_paragraphs

CORRECTED = from_paragraphs([
    ("interviewerin", "Wie war das damals in der Schule für Sie?"),
    ("befragte", "Das war eine gute Zeit, ich bin gerne hingegangen."),
    ("interviewerin", "Und die Lehrer?"),
    ("befragte", "Die waren streng, aber gerecht."),
])
RAW_TXT = """\
[00:00:00.000 --> 00:00:01.000] SPEAKER_00: Hallo, läuft das schon?

[00:00:02.000 --> 00:00:05.000] SPEAKER_00: Wie war das damals in der Schule für Sie? Das war

[00:00:05.000 --> 00:00:09.000] SPEAKER_01: eine gute Zeit, ich bin gerne hingegangen.

[00:00:10.000 --> 00:00:11.000] SPEAKER_00: Und die Lehrer?

[00:00:12.000 --> 00:00:15.000] SPEAKER_01: Die waren streng, aber gerecht.
"""


def test_pair_files_matches_by_name_and_reports_the_rest(tmp_path):
    for name in ["NB01.m4a", "NB01 korrigiert.docx", "NB02.mp3", "NB02.docx", "NB02 alt.docx",
                 "NB03.wav", "NB04.docx", "~$NB01 korrigiert.docx", "notes.txt"]:
        (tmp_path / name).write_text("x")
    pairs, problems = pair_files(tmp_path)
    assert [(a.name, d.name) for a, d in pairs] == [
        ("NB01.m4a", "NB01 korrigiert.docx"), ("NB02.mp3", "NB02.docx"),
    ]
    assert problems == [
        "NB03.wav: no corrected document named NB03….docx",
        "NB02 alt.docx: no audio file with a matching name",
        "NB04.docx: no audio file with a matching name",
    ]


def test_score_trims_small_talk_and_counts_speaker_errors(tmp_path):
    interview = tmp_path / "NB01"
    interview.mkdir()
    transcript_path(interview, "pyannote").write_text(RAW_TXT, encoding="utf-8")
    (interview / "timings.json").write_text(json.dumps({"pyannote": {
        "audio_seconds": 60, "diarization_seconds": 6, "transcription_seconds": 12, "flagged": 1,
    }}))
    row = score("NB01", interview, CORRECTED, "pyannote")
    assert row["trimmed_raw_words"] == 4  # "hallo läuft das schon"
    assert row["errors"] == 0
    assert row["wrong_speaker"] == 2  # "das war" under the interviewer
    assert row["changes_exact"] == 2 and row["changes_shifted"] == 1
    assert row["flagged_short_turns"] == 1 and row["run_minutes"] == 0.3
    assert score("NB01", interview, CORRECTED, "nemotron") is None


def test_speakerless_setup_gets_word_error_rate_only(tmp_path):
    interview = tmp_path / "NB01"
    interview.mkdir()
    transcript_path(interview, "none").write_text(
        "Wie war das damals in der Schule für Sie? Das war eine gute Zeit, ich bin gerne "
        "hingegangen. Und die Lehrer? Die waren streng und gerecht.", encoding="utf-8")
    row = score("NB01", interview, CORRECTED, "none")
    assert row["errors"] == 1
    assert "wrong_speaker" not in row


def test_summary_files_hold_totals_and_no_transcript_text(tmp_path):
    interview = tmp_path / "NB01"
    interview.mkdir()
    transcript_path(interview, "pyannote").write_text(RAW_TXT, encoding="utf-8")
    rows = [score("NB01", interview, CORRECTED, "pyannote"),
            score("NB02", interview, CORRECTED, "pyannote")]
    assert totals(rows, list(SETUPS))[0]["reference_words"] == 2 * rows[0]["reference_words"]
    write_summary(tmp_path, rows, list(SETUPS))
    for name in ("summary.md", "summary.csv"):
        text = (tmp_path / name).read_text(encoding="utf-8").casefold()
        assert "all (2)" in text
        for word in ("schule", "lehrer", "gerecht"):
            assert word not in text
