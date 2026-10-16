import pytest

from deid_flag import Flag
from deid_llm import build_prompt, check_flags, check_local_url, keep
from transcript_to_docx import parse_transcript

SAMPLE = """\
[00:00:01.000 --> 00:00:05.000] SPEAKER_00 (Interviewerin): Wie war das?

[00:00:06.000 --> 00:00:20.000] SPEAKER_01 (Befragter): Der Rektor, Herr Wyss, war in Wald.
"""


def flags():
    return [
        Flag(1, 4, 10, "PERSON", "Rektor", 0.7, "gliner"),
        Flag(1, 12, 21, "PERSON", "Herr Wyss", 0.9, "gliner"),
        Flag(1, 30, 34, "LOCATION", "Wald", 0.8, "gliner+seed"),
    ]


def test_check_local_url_refuses_remote_servers():
    assert check_local_url("http://localhost:11434/") == "http://localhost:11434"
    assert check_local_url("http://127.0.0.1:11434") == "http://127.0.0.1:11434"
    with pytest.raises(ValueError, match="this machine"):
        check_local_url("https://api.example.com")


def test_build_prompt_lists_numbered_spans_after_the_text():
    prompt = build_prompt("Der Rektor, Herr Wyss.", [(0, "Rektor", "PERSON")])
    assert prompt == 'Text:\nDer Rektor, Herr Wyss.\n\nMarkierungen:\n0: "Rektor" (vermutet: PERSON)'


def test_check_flags_sets_verdicts_per_turn_and_keep_drops_only_clear_non_names():
    turns = parse_transcript(SAMPLE)
    calls = []

    def ask(system, prompt):
        calls.append(prompt)
        return {"items": [
            {"id": 0, "verdict": "not_name", "reason": "Berufsbezeichnung"},
            {"id": 1, "verdict": "name", "reason": "Nachname mit Anrede"},
            {"id": 2, "verdict": "not_name", "reason": "Wald"},
        ]}

    checked = check_flags(turns, flags(), ask)
    assert len(calls) == 1 and turns[1].text in calls[0]
    assert [(f.verdict, keep(f)) for f in checked] == [
        ("not_name", False),
        ("name", True),
        ("not_name", True),  # seeded names are never dropped
    ]
    assert checked[0].reason == "Berufsbezeichnung"


def test_check_flags_keeps_everything_when_the_answer_is_missing_or_the_call_fails():
    turns = parse_transcript(SAMPLE)

    checked = check_flags(turns, flags(), lambda s, p: {"items": [{"id": 0, "verdict": "maybe"}]})
    assert [f.verdict for f in checked] == ["unsure", "unsure", "unsure"]

    def broken(system, prompt):
        raise OSError("connection refused")

    messages = []
    checked = check_flags(turns, flags(), broken, progress=messages.append)
    assert all(keep(f) for f in checked)
    assert any("keeping its flags" in m for m in messages)
