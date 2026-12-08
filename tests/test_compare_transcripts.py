from pathlib import Path

import docx

from compare_transcripts import Word, compared_tokens, docx_turns, load_words, passages


def words(text: str) -> list[Word]:
    return [Word(token, key, None) for _, token, key in compared_tokens(text)]


def categories(ref: str, base: str, cand: str) -> list[str]:
    return [p.category for p in passages(words(ref), words(base), words(cand))]


def test_identical_transcripts_have_no_passages():
    assert categories("Ich bin in Wald.", "ich bin in wald", "Ich bin in Wald") == []


def test_candidate_differs_where_the_correction_kept_the_baseline():
    found = passages(words("im BBZ Seetal unterrichtet"), words("im BBZ Seetal unterrichtet"),
                     words("im BBZ Sittel unterrichtet"))
    assert [p.category for p in found] == ["candidate"]
    assert found[0].ref == (2, 3) and found[0].cand == (2, 3)


def test_candidate_had_what_the_correction_fixed():
    assert categories("eine Lehre als Elektroniker", "ein Lehrer als Elektroniker",
                      "eine Lehre als Elektroniker") == ["candidate_right"]


def test_both_models_agree_against_the_correction():
    assert categories("an der Rychenbergstrasse", "an der Ritschenbergstrasse",
                      "an der Ritschenbergstrasse") == ["models_agree"]


def test_all_three_differ():
    assert categories("in Rüti", "in Rutti", "in Ruti") == ["all_differ"]


def test_dropped_and_inserted_words_are_passages():
    dropped = passages(words("Ja also ich bin 42"), words("Ja also ich bin 42"), words("ich bin 42"))
    assert [p.category for p in dropped] == ["candidate"] and dropped[0].cand[0] == dropped[0].cand[1]
    inserted = passages(words("den Rektor"), words("den Rektor"), words("den Rektor der Schweiz"))
    assert [p.category for p in inserted] == ["candidate"]
    assert inserted[0].cand == (1, 4)


def test_fillers_case_punctuation_and_eszett_are_ignored():
    assert categories("Strasse, gross.", "äh Strasse gross", "Straße äh Groß") == []


def test_nearby_differences_merge_into_one_passage():
    ref = "eins zwei drei vier fünf sechs"
    base, cand = words("eins zwo drei vier fünf sechs"), words("eins zwei drei vier fünf sex")
    assert len(passages(words(ref), base, cand)) == 2
    assert len(passages(words(ref), base, cand, merge=3)) == 1


def test_docx_reads_turns_times_and_tracked_insertions(tmp_path: Path):
    document = docx.Document()
    document.add_heading("interview", 1)
    document.add_paragraph("Markiert zur Anonymisierung: Person")
    document.add_paragraph("Befragte")
    document.add_paragraph("01:05  Ich bin in Wald")
    document.add_paragraph("aufgewachsen.")  # no time: continues the turn
    document.add_paragraph("1:02:03  Ende.")
    path = tmp_path / "t.docx"
    document.save(path)

    turns = docx_turns(path)

    assert turns[0] == (None, "Befragte")  # speaker label without the style: kept as text
    assert turns[1] == (65.0, "Ich bin in Wald aufgewachsen.")
    assert turns[2] == (3723.0, "Ende.")
    times = [w.time for w in load_words(path) if w.key in {"ich", "aufgewachsen"}]
    assert times[0] == 65.0 and 65.0 < times[1] < 3723.0
