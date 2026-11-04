import deid_llm
import pytest

from deid_flag import Flag
from deid_llm import (
    RESPONSE_SCHEMA, DEFAULT_URL, build_prompt, check_flags, check_local_url, keep,
    make_ask, resolve_model, strata_request_body,
)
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


MODELS_JSON = """\
{
  "providers": {
    "strata": {
      "name": "Strata local (swift-iq2_xs)",
      "baseUrl": "http://127.0.0.1:8080/v1",
      "apiKey": "sk-strata-abc",
      "api": "openai-completions",
      "models": [{"id": "swift-iq2_xs", "maxTokens": 4096}]
    },
    "cloud": {
      "name": "Remote OpenAI",
      "baseUrl": "https://api.openai.com/v1",
      "apiKey": "sk-x",
      "api": "openai-completions",
      "models": [{"id": "gpt-x", "maxTokens": 1024}]
    }
  }
}
"""


def models_file(tmp_path):
    path = tmp_path / "models.json"
    path.write_text(MODELS_JSON, encoding="utf-8")
    return path


def test_resolve_model_reads_endpoint_key_and_output_cap_from_models_json(tmp_path):
    target = resolve_model("swift-iq2_xs", models_file(tmp_path))
    assert target["endpoint"] == "http://127.0.0.1:8080/v1/chat/completions"
    assert target["api_key"] == "sk-strata-abc"
    assert target["max_tokens"] == 4096


def test_resolve_model_refuses_a_remote_provider_and_unknown_models(tmp_path):
    path = models_file(tmp_path)
    with pytest.raises(ValueError, match="this machine"):
        resolve_model("gpt-x", path)
    assert resolve_model("gemma4:12b", path) is None
    assert resolve_model("swift-iq2_xs", tmp_path / "missing.json") is None


def test_strata_body_constraints_the_answer_and_caps_reasoning_by_default():
    body = strata_request_body("swift-iq2_xs", "sys", "prompt", think=False, max_tokens=4096)
    assert body["response_format"]["json_schema"]["schema"] == RESPONSE_SCHEMA
    assert body["temperature"] == 0 and body["max_tokens"] == 4096
    assert body["reasoning_effort"] == "none"
    assert "reasoning_effort" not in strata_request_body(
        "swift-iq2_xs", "sys", "prompt", think=True, max_tokens=4096
    )


def test_make_ask_picks_models_json_models_and_falls_back_to_ollama(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(deid_llm, "PI_MODELS_PATH", models_file(tmp_path))
    monkeypatch.setattr(
        deid_llm, "ollama_ask",
        lambda model, url, think: seen.append((model, url, think)) or (lambda s, p: {}),
    )
    make_ask("swift-iq2_xs", DEFAULT_URL, False)
    assert seen == []  # strata path, Ollama not touched
    make_ask("gemma4:12b", DEFAULT_URL, True)
    assert seen == [("gemma4:12b", DEFAULT_URL, True)]


def test_strata_ask_reports_an_empty_answer_as_a_failed_turn(tmp_path, monkeypatch):
    import io
    import json as json_

    monkeypatch.setattr(deid_llm, "PI_MODELS_PATH", models_file(tmp_path))
    reply = {"choices": [{"message": {"content": None, "reasoning_content": "..."}}]}
    monkeypatch.setattr(
        deid_llm.urllib.request, "urlopen",
        lambda request, timeout: io.BytesIO(json_.dumps(reply).encode()),
    )
    ask = make_ask("swift-iq2_xs", DEFAULT_URL, False)
    with pytest.raises(ValueError, match="empty answer"):
        ask("sys", "prompt")
