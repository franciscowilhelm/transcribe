import deid_llm
import pytest

from deid_flag import Flag
from deid_llm import (
    OPENVINO_MODEL_FILE, RESPONSE_SCHEMA, DEFAULT_URL, build_prompt, check_flags,
    check_local_url, check_openvino_target, keep, make_ask, resolve_model,
    strata_request_body,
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
        lambda model, url, think, **kw: seen.append((model, url, think)) or (lambda s, p: {}),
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


class FakeLLM(deid_llm.LocalLLM):
    """Server states come from a list: None is up, a string is why it is down."""

    def __init__(self, states, answers=None):
        self.states = list(states)
        self.calls = 0
        self.answers = list(answers or [])
        super().__init__(self._answer, self._probe, "fake-model at http://127.0.0.1:8080/v1")

    def _probe(self):
        return self.states.pop(0) if len(self.states) > 1 else self.states[0]

    def _answer(self, system, prompt):
        self.calls += 1
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def keys(*pressed):
    pressed = list(pressed)
    return lambda timeout: pressed.pop(0) if pressed else None


def test_wait_retries_until_the_server_comes_up(monkeypatch):
    messages = []
    llm = FakeLLM(["not reachable", "not reachable", "still loading the model", None])
    assert deid_llm.wait_until_ready(llm, messages.append, key=keys(), interactive=True)
    assert "not available: not reachable" in messages[0]
    assert "Enter to retry" in messages[1]
    assert any("still loading" in m for m in messages)
    assert messages[-1].startswith("✓")


def test_wait_can_be_skipped_with_s_and_then_stays_skipped():
    llm = FakeLLM(["not reachable"])
    assert not deid_llm.wait_until_ready(llm, lambda _: None, key=keys("", "s"), interactive=True)
    assert llm.skipped
    assert not deid_llm.wait_until_ready(llm, lambda _: None, key=keys(), interactive=True)


def test_wait_gives_up_unattended_after_max_wait(monkeypatch):
    clock = iter(range(0, 10_000, 10))
    monkeypatch.setattr(deid_llm.time, "monotonic", lambda: next(clock))
    messages = []
    llm = FakeLLM(["not reachable"])
    assert not deid_llm.wait_until_ready(
        llm, messages.append, max_wait=30, key=keys(), interactive=False
    )
    assert llm.skipped and "Gave up" in messages[-1]
    assert "for up to 0.5 min" in messages[1]


def test_check_flags_waits_for_the_server_before_the_first_call():
    turns = parse_transcript(SAMPLE)
    answer = {"items": [{"id": i, "verdict": "not_name"} for i in range(3)]}
    llm = FakeLLM([None], answers=[answer])
    order = []
    llm._ask = lambda system, prompt: order.append("ask") or answer
    check_flags(turns, flags(), llm, wait=lambda ask, progress: order.append("wait") or True)
    assert order == ["wait", "ask"]


def test_check_flags_retries_a_turn_when_the_server_drops():
    import urllib.error

    turns = parse_transcript(SAMPLE)
    refused = urllib.error.URLError(ConnectionRefusedError(61, "Connection refused"))
    ok = {"items": [{"id": i, "verdict": "name"} for i in range(3)]}
    llm = FakeLLM(["not reachable"], answers=[refused, ok])
    waits = []
    checked = check_flags(turns, flags(), llm, wait=lambda ask, progress: waits.append(1) or True)
    assert len(waits) == 2  # once up front, once after the refused call
    assert llm.calls == 2
    assert all(f.verdict == "name" for f in checked)


def test_check_flags_keeps_everything_when_the_wait_is_skipped():
    turns = parse_transcript(SAMPLE)
    llm = FakeLLM(["not reachable"])
    checked = check_flags(turns, flags(), llm, wait=lambda ask, progress: False)
    assert llm.calls == 0
    assert all(keep(f) and f.verdict == "unsure" for f in checked)


def test_server_down_tells_refused_from_slow_or_bad_answers():
    import urllib.error

    assert deid_llm.server_down(urllib.error.URLError(ConnectionRefusedError()))
    assert not deid_llm.server_down(urllib.error.URLError(TimeoutError()))
    assert not deid_llm.server_down(TimeoutError())
    assert not deid_llm.server_down(ValueError("bad json"))


BATCH_SAMPLE = """\
[00:00:01.000 --> 00:00:05.000] SPEAKER_00: Wie war das bei Herrn Wyss?
[00:00:06.000 --> 00:00:20.000] SPEAKER_01: Der Rektor, Herr Wyss, war in Wald.
[00:00:21.000 --> 00:00:25.000] SPEAKER_00: Und in Bern?
"""


def batch_flags():
    return [
        Flag(0, 20, 25, "PERSON", "Wyss", 0.9, "gliner"),
        Flag(1, 4, 10, "PERSON", "Rektor", 0.7, "gliner"),
        Flag(1, 12, 21, "PERSON", "Herr Wyss", 0.9, "gliner"),
        Flag(2, 7, 11, "LOCATION", "Bern", 0.8, "gliner"),
    ]


def test_build_batch_prompt_numbers_ids_across_sections():
    single = deid_llm.build_batch_prompt([("Der Rektor.", [(0, "Rektor", "PERSON")])])
    assert single == build_prompt("Der Rektor.", [(0, "Rektor", "PERSON")])
    prompt = deid_llm.build_batch_prompt([
        ("Erster Text.", [(0, "Wyss", "PERSON")]),
        ("Zweiter Text.", [(1, "Bern", "LOCATION")]),
    ])
    assert "Abschnitt 1:\nErster Text.\n\nAbschnitt 2:\nZweiter Text." in prompt
    assert '1: "Bern" (Abschnitt 2, vermutet: LOCATION)' in prompt


def test_plan_batches_respects_turns_context_and_output_cap():
    turns = parse_transcript(BATCH_SAMPLE)
    by_turn = {0: [1], 1: [1, 2], 2: [1]}
    assert deid_llm.plan_batches(by_turn, turns) == [[0], [1], [2]]
    assert deid_llm.plan_batches(by_turn, turns, turns_per_call=2) == [[0, 1], [2]]
    assert deid_llm.plan_batches(by_turn, turns, turns_per_call=10) == [[0, 1, 2]]
    # Each flag's verdict needs ~40 output tokens: a cap of 100 fits two flags.
    assert deid_llm.plan_batches(by_turn, turns, 10, max_output=100) == [[0], [1], [2]]
    # A context too small for two turns still gives every turn its own call.
    tiny = len(deid_llm.SYSTEM_PROMPT) // deid_llm.CHARS_PER_TOKEN + 60
    assert deid_llm.plan_batches(by_turn, turns, 10, context=tiny) == [[0], [1], [2]]


def test_check_flags_maps_batched_answers_back_to_their_flags():
    turns = parse_transcript(BATCH_SAMPLE)
    prompts = []

    def ask(system, prompt):
        prompts.append(prompt)
        return {"items": [
            {"id": 0, "verdict": "name", "reason": "Nachname"},
            {"id": 1, "verdict": "not_name", "reason": "Funktion"},
            {"id": 2, "verdict": "name", "reason": "Anrede mit Name"},
            {"id": 3, "verdict": "name", "reason": "Stadt"},
        ]}

    checked = check_flags(turns, batch_flags(), ask, turns_per_call=10, context=32768)
    assert len(prompts) == 1 and "Abschnitt 3:" in prompts[0]
    assert [(f.text, f.verdict) for f in checked] == [
        ("Wyss", "name"), ("Rektor", "not_name"), ("Herr Wyss", "name"), ("Bern", "name"),
    ]


def export_dir(tmp_path):
    """A directory that looks like an OpenVINO export."""
    (tmp_path / OPENVINO_MODEL_FILE).write_text("<net/>", encoding="utf-8")
    return tmp_path


def test_check_openvino_target_accepts_a_device_this_machine_has(tmp_path):
    model_dir, device = check_openvino_target(
        export_dir(tmp_path), "gpu", devices=lambda: ["CPU", "GPU", "NPU"]
    )
    assert (model_dir, device) == (tmp_path, "GPU")
    # A multi-GPU box lists GPU.0/GPU.1; plain GPU still means the first one.
    assert check_openvino_target(
        tmp_path, "GPU", devices=lambda: ["CPU", "GPU.0", "GPU.1"]
    )[1] == "GPU"


def test_check_openvino_target_rejects_setup_mistakes_instead_of_waiting(tmp_path):
    here = lambda: ["CPU", "GPU"]  # noqa: E731
    with pytest.raises(ValueError, match="takes one of"):
        check_openvino_target(export_dir(tmp_path), "TPU", devices=here)
    with pytest.raises(ValueError, match=OPENVINO_MODEL_FILE):
        check_openvino_target(tmp_path / "empty", "GPU", devices=here)
    with pytest.raises(ValueError, match="NPU is not available here"):
        check_openvino_target(export_dir(tmp_path), "NPU", devices=here)


def test_check_openvino_target_names_a_vision_language_export(tmp_path):
    """Many OpenVINO repos ship a VLM export, which LLMPipeline cannot drive."""
    (tmp_path / deid_llm.OPENVINO_VLM_FILE).write_text("<net/>", encoding="utf-8")
    with pytest.raises(ValueError, match="vision-language export"):
        check_openvino_target(tmp_path, "GPU", devices=lambda: ["CPU", "GPU"])


def test_openvino_label_prefers_the_hugging_face_repo_over_the_commit_hash(tmp_path):
    snapshot = tmp_path / "models--OpenVINO--Qwen3-4B-int4-ov" / "snapshots" / "b467368d"
    assert deid_llm.openvino_label(snapshot) == "OpenVINO/Qwen3-4B-int4-ov"
    assert deid_llm.openvino_label(tmp_path / "my-export") == "my-export"


def test_make_ask_with_a_device_runs_in_process_and_never_waits(tmp_path, monkeypatch):
    built = []
    monkeypatch.setattr(deid_llm, "openvino_devices", lambda: ["CPU", "GPU"])
    monkeypatch.setattr(
        deid_llm, "ollama_ask",
        lambda *a, **kw: built.append("ollama") or (lambda s, p: {}),
    )
    llm = make_ask(str(export_dir(tmp_path)), DEFAULT_URL, False, device="GPU")
    assert built == []  # no server backend was consulted
    # An in-process pipeline cannot be down, so the check never waits for it.
    assert llm.probe() is None
    assert deid_llm.wait_until_ready(llm) is True
    assert "GPU" in llm.label and llm.max_output == deid_llm.OPENVINO_MAX_TOKENS


def test_make_ask_says_when_models_json_is_missing(tmp_path, monkeypatch):
    """A Strata model on a machine without pi falls through to Ollama; the label
    has to say why, or the run reports it as an unavailable Ollama model."""
    monkeypatch.setattr(deid_llm, "PI_MODELS_PATH", tmp_path / "nope.json")
    monkeypatch.setattr(deid_llm, "ollama_ask", lambda *a, **kw: (lambda s, p: {}))
    assert "does not exist" in make_ask("swift-iq2_xs", DEFAULT_URL, False).label
    monkeypatch.setattr(deid_llm, "PI_MODELS_PATH", models_file(tmp_path))
    assert "does not exist" not in make_ask("gemma4:12b", DEFAULT_URL, False).label
