from speaker_switch_eval import (
    align,
    change_distances,
    evaluate,
    from_paragraphs,
    read_transcript,
    report,
    tokenize,
    trim_ends,
)
from transcript_to_docx import build_document, parse_transcript

REFERENCE = [
    ("Interviewerin", "Wie war das damals in der Schule für Sie?"),
    ("Befragter", "Das war eine gute Zeit, ich bin gerne hingegangen."),
    ("Interviewerin", "Mhm."),
    ("Befragter", "Und die Lehrer waren streng, aber gerecht."),
]


def test_tokenize_ignores_case_punctuation_and_eszett():
    assert tokenize("Die Straße, heißt es.") == ["die", "strasse", "heisst", "es"]


def test_tokenize_drops_transcriber_notes():
    assert tokenize("Ja. *lacht* [korrigiert den Namen] (…) Gut.") == ["ja", "gut"]


def test_docx_reader_skips_headings_and_reads_misstyled_timestamped_text(tmp_path):
    from docx import Document
    from transcript_to_docx import SPEAKER_STYLE, TEXT_STYLE, add_styles

    document = Document()
    add_styles(document)
    document.add_heading("Minute 21", level=1)
    document.add_paragraph("Befragte", style=SPEAKER_STYLE)
    document.add_paragraph("0:00:32\u2003Ja, okay.", style=SPEAKER_STYLE)
    document.add_heading("Minute 28", level=1)
    document.add_paragraph("Interviewerin", style=SPEAKER_STYLE)
    document.add_paragraph("0:00:34\u2003Gut.", style=TEXT_STYLE)
    path = tmp_path / "corrected.docx"
    document.save(path)

    transcript = read_transcript(path)
    assert transcript.words == ["ja", "okay", "gut"]
    assert transcript.speakers == ["befragte", "befragte", "interviewerin"]
    assert transcript.stray_paragraphs == 0


def test_align_counts_each_kind_of_edit():
    ops = align("a b c d e f".split(), "a x c d f g".split())
    assert [op.kind for op in ops] == ["match", "sub", "match", "match", "ins", "match", "del"]


def test_change_distances_count_from_the_change():
    assert change_distances(6, [3]) == [3, 2, 1, 1, 2, 3]


def test_identical_transcripts_have_no_errors_even_with_other_labels():
    raw = from_paragraphs([(f"SPEAKER_{name == 'Befragter':02d}", text) for name, text in REFERENCE])
    result = evaluate(raw, from_paragraphs(REFERENCE))
    assert result["words"]["wer"] == 0
    assert result["all"]["wrong_speaker"] == 0
    assert result["speaker_changes"] == {
        "reference": 3, "raw": 3, "exact": 3, "shifted": 0, "missed": 0, "added": 0,
    }
    assert result["short_turns_reference"] == {"count": 1, "found_in_other": 1, "share": 1.0}


def test_shifted_change_puts_words_under_the_wrong_speaker():
    raw = from_paragraphs([
        ("Interviewerin", "Wie war das damals in der Schule für Sie? Das war"),
        ("Befragter", "eine gute Zeit, ich bin gerne hingegangen."),
        ("Interviewerin", "Mhm."),
        ("Befragter", "Und die Lehrer waren streng, aber gerecht."),
    ])
    result = evaluate(raw, from_paragraphs(REFERENCE))
    assert result["words"]["wer"] == 0
    assert result["all"]["wrong_speaker"] == 2
    assert result["near_change"]["wrong_speaker"] == 2
    assert result["speaker_changes"]["exact"] == 2
    assert result["speaker_changes"]["shifted"] == 1


def test_lost_backchannel_and_error_at_the_change():
    raw = from_paragraphs([
        ("Interviewerin", "Wie war das damals in der Schule für"),
        ("Befragter", "Sie das war eine gute Zeit, ich bin gerne hingegangen. "
                      "Und die Lehrer waren streng, aber gerecht."),
    ])
    result = evaluate(raw, from_paragraphs(REFERENCE))
    assert result["words"]["missing_from_raw"] == 1  # "Mhm"
    assert result["short_turns_reference"]["found_in_other"] == 0
    assert result["speaker_changes"]["missed"] == 2
    assert result["near_change"]["errors"] == 1
    assert result["away_from_change"]["errors"] == 0


def test_reads_docx_and_txt_and_reports_no_transcript_text(tmp_path):
    text = "\n\n".join(
        f"[00:00:{index:02d}.000 --> 00:00:{index:02d}.500] SPEAKER_{name == 'Befragter':02d} "
        f"({name}): {turn}"
        for index, (name, turn) in enumerate(REFERENCE)
    )
    txt = tmp_path / "interview_transcript.txt"
    txt.write_text(text, encoding="utf-8")
    docx = tmp_path / "interview.docx"
    document = build_document(parse_transcript(text), "Interview", {}, True, flags={})
    document.add_paragraph("Ja, genau.")  # typed in Word, without a transcript style
    document.save(docx)

    from_docx, from_txt = read_transcript(docx), read_transcript(txt)
    assert from_docx.words == from_txt.words + ["ja", "genau"]
    assert from_docx.stray_paragraphs == 1
    assert "00" not in from_docx.words  # timestamps are not words

    output = report(evaluate(from_txt, from_docx))
    assert "only in raw" in output
    for word in ("Schule", "Lehrer", "Interviewerin", "Befragter"):
        assert word.casefold() not in output.casefold()


def test_lost_and_inserted_stretches_are_counted():
    reference = "eins zwei drei vier fünf sechs sieben acht neun zehn".split()
    raw = "eins zwei äh hm hm drei neun zehn".split()  # 5 lost, one 3-word insertion
    result = evaluate(from_paragraphs([("A", " ".join(raw))]),
                      from_paragraphs([("A", " ".join(reference))]))
    assert result["lost_stretches"] == {"count": 1, "words": 5}
    assert result["inserted_stretches"] == {"count": 1, "words": 3}


def test_trim_ends_keeps_the_shared_stretch():
    raw = from_paragraphs([("A", "hallo noch kurz zur technik"), ("A", "wie war das damals in der schule"),
                           ("B", "das war gut danke tschüss")])
    ref = from_paragraphs([("I", "wie war das damals in der schule"), ("B", "das war gut")])
    raw_cut, ref_cut, trimmed = trim_ends(raw, ref)
    assert raw_cut.words == ref_cut.words == ref.words
    assert trimmed == {"raw_start": 5, "raw_end": 2, "reference_start": 0, "reference_end": 0}
