import pytest

from deid_flag import (
    Flag,
    evaluate,
    find_occurrences,
    is_function_words,
    merge,
    read_seeds,
    snap_to_words,
    spread,
)
from transcript_to_docx import parse_transcript

SAMPLE = """\
[00:00:01.000 --> 00:00:05.000] SPEAKER_00 (Interviewerin): Wie war das mit Herrn Wyss?

[00:00:06.000 --> 00:00:20.000] SPEAKER_01 (Befragter): Der Wyss war Rektor in Wald, und Wyssenbach liegt im Wald.
"""


def test_find_occurrences_matches_whole_words_only():
    text = "Der Wyss war Rektor, Wyssenbach nicht, Wyss schon."
    assert find_occurrences(text, "Wyss") == [(4, 8), (39, 43)]


def test_snap_to_words_widens_spans_that_cut_words():
    text = "Er hat gesagt, dass"
    assert snap_to_words(text, 9, 13) == (7, 13)
    assert snap_to_words(text, 0, 2) == (0, 2)


def test_is_function_words_rejects_pronouns_but_keeps_names():
    stop_words = {"ich", "sie", "mein"}
    assert is_function_words("Sie", stop_words)
    assert is_function_words("mein", stop_words)
    assert not is_function_words("mein Papi", stop_words)
    assert not is_function_words("Sandra", stop_words)


def test_merge_joins_overlaps_and_keeps_best_model_label():
    flags = [
        Flag(0, 10, 16, "LOCATION", "Wyss", 0.4, "spacy"),
        Flag(0, 10, 20, "PERSON", "Wyss", 0.9, "gliner"),
        Flag(0, 30, 34, "LOCATION", "Wald", 1.0, "spread"),
        Flag(1, 10, 16, "PERSON", "Wyss", 0.8, "gliner"),
    ]
    merged = merge(flags)
    assert [(f.turn, f.start, f.end, f.category, f.source) for f in merged] == [
        (0, 10, 20, "PERSON", "gliner+spacy"),
        (0, 30, 34, "LOCATION", "spread"),
        (1, 10, 16, "PERSON", "gliner"),
    ]


def test_spread_flags_every_occurrence_of_spreadable_and_seeded_names():
    turns = parse_transcript(SAMPLE)
    detected = [[
        Flag(1, 4, 8, "PERSON", "Wyss", 0.9, "gliner"),
        Flag(1, 13, 19, "PERSON", "Rektor", 0.7, "gliner"),
    ]]
    result = spread([turns], detected, {"Wald": "LOCATION"}, spreadable={"Wyss"})[0]
    found = {(f.turn, turns[f.turn].text[f.start:f.end], f.source) for f in result}
    # "Wyss" spreads to the other turn; "Rektor" is not spreadable and stays put
    assert found == {
        (0, "Wyss", "spread"),
        (1, "Wyss", "gliner+spread"),
        (1, "Rektor", "gliner"),
        (1, "Wald", "seed"),
    }
    # Both "Wald" in turn 1, but not "Wyssenbach"
    assert sum(f.text == "Wald" for f in result) == 2
    assert not any(f.text.startswith("Wyssenbach") for f in result)


def test_read_seeds_defaults_to_person_and_rejects_unknown_categories(tmp_path):
    path = tmp_path / "seeds.txt"
    path.write_text("# known names\nSandra Moser\nLOCATION\tWald\n", encoding="utf-8")
    assert read_seeds(path) == {"Sandra Moser": "PERSON", "Wald": "LOCATION"}

    path.write_text("JOB\tRektor\n", encoding="utf-8")
    with pytest.raises(ValueError, match="seed category"):
        read_seeds(path)


def test_evaluate_reports_recall_misses_and_wrongly_flagged_occupations(tmp_path):
    turns = parse_transcript(SAMPLE)
    key = tmp_path / "key.tsv"
    key.write_text(
        "category\tsurface_form\tcanonical\tnote\n"
        "PERSON\tWyss\tWyss\t\n"
        "LOCATION\tWald\tWald\t\n"
        "OCCUPATION\tRektor\tRektor\t\n",
        encoding="utf-8",
    )
    flags = [
        Flag(1, 4, 8, "PERSON", "Wyss", 0.9, "gliner"),
        Flag(1, 13, 19, "PERSON", "Rektor", 0.7, "gliner"),
    ]
    report = evaluate(turns, flags, key)
    assert "PERSON        recall: mentions 1/2 (50%), entities 1/1 (100%)" in report
    assert "LOCATION      recall: mentions 0/2 (0%), entities 0/1 (0%)" in report
    assert "OCCUPATION    wrongly flagged: 1/1 mentions" in report
