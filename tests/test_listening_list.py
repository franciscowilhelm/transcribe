import json

from docx import Document

import listening_list
from listening_list import Timed, find_spots, make, read_verdict, tally
from speaker_switch_eval import from_paragraphs

REFERENCE = from_paragraphs([
    ("interviewerin", "Wie war das damals in der Schule für Sie?"),
    ("befragte", "Also das war eine gute Zeit, ich bin gerne hingegangen, und die Lehrer waren streng."),
    ("interviewerin", "Mhm."),
    ("befragte", "Aber gerecht, das muss ich sagen."),
])


def timed(paragraphs):
    t = Timed([], [], [])
    clock = 0.0
    for speaker, text in paragraphs:
        for token in text.casefold().replace(",", "").replace(".", "").replace("?", "").split():
            t.tokens.append(token); t.times.append(clock); t.speakers.append(speaker)
            clock += 0.5
    return t


# first setup: right words, but "also das war" under the interviewer
FIRST = timed([
    ("S0", "Wie war das damals in der Schule für Sie also das war"),
    ("S1", "eine gute Zeit ich bin gerne hingegangen und die Lehrer waren streng"),
    ("S0", "Mhm"),
    ("S1", "Aber gerecht das muss ich sagen"),
])
# second setup: right speakers, one misheard word and no "also"
SECOND = timed([
    ("S0", "Wie war das damals in der Schule für Sie"),
    ("S1", "das war eine gute Zeit ich bin gerne hingegangen und die Lehrer waren strenger"),
    ("S0", "Mhm"),
    ("S1", "Aber gerecht das muss ich sagen"),
])


def test_find_spots_separates_word_speaker_and_filler_spots():
    spots = find_spots(FIRST, SECOND, REFERENCE)
    kinds = [(s.kind, s.reference_has) for s in spots]
    # "das war" under different speakers, plus an "also" only the first has
    assert ("speaker", "neither") in kinds
    assert ("words", "first") in kinds  # streng / strenger: the correction has the first
    assert all("**" in s.first or "**" in s.second for s in spots)
    assert all("[befragte]" in s.first + s.second for s in spots)


def test_make_and_tally_round_trip(tmp_path, monkeypatch, capsys):
    folder = tmp_path
    (folder / "NB01.m4a").write_text("x")
    (folder / "NB01.docx").write_text("x")
    interview = folder / "comparison" / "NB01"
    interview.mkdir(parents=True)
    for name in ("pyannote", "nemotron"):
        (interview / f"{name}_transcript.json").write_text("{}")
    sides = {"pyannote": FIRST, "nemotron": SECOND}
    monkeypatch.setattr(listening_list, "read_transcript", lambda path: REFERENCE)
    monkeypatch.setattr(listening_list, "read_timed",
                        lambda path: sides[path.name.split("_")[0]])
    make.overwrite = False
    assert make(folder, "pyannote", "nemotron", 0, True, 1) == 0
    key = json.loads((folder / "comparison" / "listening_list.key.json").read_text())
    document = Document(folder / "comparison" / "listening_list.docx")
    table = document.tables[0]
    # answer every spot with the version the key says is the nemotron one
    for row in table.rows[1:]:
        entry = key["spots"][f"NB01#{row.cells[0].text}"]
        row.cells[5].text = "A" if entry["a"] == "nemotron" else "B"
    document.save(folder / "comparison" / "listening_list.docx")
    capsys.readouterr()
    assert tally(folder) == 0
    output = capsys.readouterr().out
    spots = len(table.rows) - 1
    assert f"{'all':34} {spots:>4} {0:>8} {spots:>8}" in output
    for word in ("schule", "lehrer", "streng"):
        assert word not in output.casefold()
    # a second make does not overwrite the verdicts
    assert make(folder, "pyannote", "nemotron", 0, True, 1) == 1


def test_read_verdict_takes_plain_answers_and_remarks():
    assert read_verdict("A") == "A" and read_verdict(" b. ") == "B"
    assert read_verdict("B (glaube ich)") == "B"
    assert read_verdict("beide") == "both" and read_verdict("Weder noch") == "neither"
    assert read_verdict("-") == "" and read_verdict("") == ""
    assert read_verdict("Übereinander gesprochen, eher A") is None
    assert read_verdict("Aber nein") is None
