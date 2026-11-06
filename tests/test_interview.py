from pathlib import Path

import questionary
import pytest

import interview
from interview import (
    Plan, ask_plan, ask_speaker_names, deid_command, docx_command, read_dotenv,
    speaker_samples, transcribe_command, transcript_for,
)

TRANSCRIPT = """\
[00:00:01.000 --> 00:00:04.000] SPEAKER_00: Grüezi, schön dass Sie da sind.
[00:00:05.000 --> 00:00:09.000] SPEAKER_01: Ja, gern.
[00:00:10.000 --> 00:00:12.000] SPEAKER_00: Erzählen Sie von Ihrer Lehre.
[00:00:13.000 --> 00:00:20.000] SPEAKER_01: Ich habe in Bern angefangen.
[00:00:21.000 --> 00:00:22.000] SPEAKER_00: Und dann?
"""


class Scripted:
    """Stands in for the questionary module: answers come from a list, in order."""

    Choice = questionary.Choice

    def __init__(self, answers):
        self.answers = list(answers)
        self.asked = []

    def _next(self, kind, message, **kwargs):
        self.asked.append((kind, message, kwargs))
        answer = self.answers.pop(0)

        class Question:
            def unsafe_ask(self_inner):
                return answer

        return Question()

    def __getattr__(self, kind):
        if kind in {"path", "confirm", "checkbox", "select", "text"}:
            return lambda message, **kwargs: self._next(kind, message, **kwargs)
        raise AttributeError(kind)


def plan_with(tmp_path, **kwargs):
    transcript = tmp_path / "a_transcript.txt"
    return Plan(transcripts=[transcript], **kwargs), transcript


def test_transcribe_command_passes_engine_speakers_and_language(tmp_path):
    audio = tmp_path / "a.m4a"
    command = transcribe_command(Plan(engine="cohere", speakers="2"), audio)
    assert command[1].endswith("transcribe.py")
    assert command[2:] == [str(audio), "-e", "cohere", "--speakers", "2", "-l", "de"]
    assert transcript_for(audio) == tmp_path / "a_transcript.txt"


def test_deid_command_takes_all_transcripts_together(tmp_path):
    seeds = tmp_path / "names.txt"
    plan = Plan(transcripts=[tmp_path / "a.txt", tmp_path / "b.txt"], llm="swift-iq2_xs",
                seeds=seeds)
    assert deid_command(plan)[2:] == [
        str(tmp_path / "a.txt"), str(tmp_path / "b.txt"),
        "--llm", "swift-iq2_xs", "--seeds", str(seeds),
    ]


def test_docx_command_uses_flags_names_and_timestamp_choice(tmp_path):
    plan, transcript = plan_with(tmp_path, no_timestamps=True)
    plan.speaker_names[transcript] = {"SPEAKER_00": "Interviewerin", "SPEAKER_01": ""}
    assert docx_command(plan, transcript)[2:] == [
        str(transcript), "--flags", str(tmp_path / "a_transcript.flags.json"),
        "--speaker-name", "SPEAKER_00=Interviewerin", "--no-timestamps",
    ]
    plan.flag_names = False
    assert "--flags" not in docx_command(plan, transcript)


def test_speaker_samples_lists_speakers_in_order_with_their_first_turns(tmp_path):
    path = tmp_path / "t.txt"
    path.write_text(TRANSCRIPT, encoding="utf-8")
    samples = speaker_samples(path)
    assert list(samples) == ["SPEAKER_00", "SPEAKER_01"]
    assert samples["SPEAKER_00"] == [
        "Grüezi, schön dass Sie da sind.", "Erzählen Sie von Ihrer Lehre.",
    ]


def test_read_dotenv_ignores_comments_and_strips_quotes(tmp_path):
    path = tmp_path / ".env"
    path.write_text('# token\nHF_TOKEN="hf_abc"\nexport OTHER=1\n\n', encoding="utf-8")
    assert read_dotenv(path) == {"HF_TOKEN": "hf_abc", "OTHER": "1"}
    assert read_dotenv(tmp_path / "missing") == {}


def no_local_llms(monkeypatch):
    """Pin discovery off: otherwise these tests see this machine's own models."""
    monkeypatch.setattr(interview, "openvino_device", lambda: None)
    monkeypatch.setattr(interview, "local_llms", lambda device=None: [])


def test_ask_plan_for_new_audio(tmp_path, monkeypatch):
    monkeypatch.setattr(interview, "openvino_device", lambda: None)
    monkeypatch.setattr(
        interview, "local_llms",
        lambda device=None: [("swift-iq2_xs on the Strata server", "swift-iq2_xs", None)],
    )
    audio = tmp_path / "a.m4a"
    audio.write_bytes(b"")
    q = Scripted([
        ["transcribe", "flag", "llm", "word"],  # steps
        "cohere", "2", "de",                    # engine, speakers, language
        ("swift-iq2_xs", None),                 # LLM: picked from the list
        "10", "65536",                          # turns per call, context
        "",                                     # no seeds
    ])
    plan = ask_plan(q, [audio])
    assert plan.audio == [audio]
    assert plan.transcripts == [transcript_for(audio)]
    assert plan.llm == "swift-iq2_xs" and plan.llm_device is None and plan.seeds is None
    assert (plan.llm_turns, plan.llm_context) == (10, 65536)
    assert deid_command(plan)[-4:] == ["--llm-turns", "10", "--llm-context", "65536"]
    assert plan.word and not plan.no_timestamps


def test_ask_plan_reuses_an_existing_transcript(tmp_path, monkeypatch):
    no_local_llms(monkeypatch)
    audio = tmp_path / "a.m4a"
    audio.write_bytes(b"")
    transcript_for(audio).write_text(TRANSCRIPT, encoding="utf-8")
    q = Scripted([False, ["word", "no_ts"]])  # don't transcribe again; steps
    plan = ask_plan(q, [audio])
    assert plan.audio == [] and plan.transcripts == [transcript_for(audio)]
    assert not plan.flag_names and plan.no_timestamps
    # Without audio to transcribe there is no transcription step to offer.
    assert [c.value for c in q.asked[1][2]["choices"]] == ["flag", "llm", "word", "no_ts"]


def test_ask_plan_refuses_to_skip_transcription_without_a_transcript(tmp_path, monkeypatch):
    no_local_llms(monkeypatch)
    audio = tmp_path / "a.m4a"
    audio.write_bytes(b"")
    with pytest.raises(SystemExit, match="keep transcription on"):
        ask_plan(Scripted([["word"]]), [audio])


def test_ask_speaker_names_defaults_and_overrides(tmp_path, capsys):
    plan, transcript = plan_with(tmp_path)
    transcript.write_text(TRANSCRIPT, encoding="utf-8")
    q = Scripted(["Interviewer", "Lehrling"])
    ask_speaker_names(q, plan)
    assert plan.speaker_names[transcript] == {"SPEAKER_00": "Interviewer", "SPEAKER_01": "Lehrling"}
    assert q.asked[0][2]["default"] == "Interviewerin"
    assert "SPEAKER_01: Ja, gern." in capsys.readouterr().out


def test_ask_plan_offers_an_openvino_export_and_passes_the_device(tmp_path, monkeypatch):
    """The in-process backend has to reach deid_flag.py as --llm-device."""
    export = tmp_path / "models--OpenVINO--Qwen3-4B-int4-ov" / "snapshots" / "abc"
    export.mkdir(parents=True)
    monkeypatch.setattr(interview, "openvino_device", lambda: "GPU")
    monkeypatch.setattr(
        interview, "local_llms",
        lambda device=None: [("Qwen3-4B on this machine's GPU, no server", str(export), "GPU")],
    )
    audio = tmp_path / "a.m4a"
    audio.write_bytes(b"")
    transcript_for(audio).write_text(TRANSCRIPT, encoding="utf-8")
    q = Scripted([
        False,                      # don't transcribe again
        ["flag", "llm"],            # steps
        (str(export), "GPU"),       # LLM: the in-process export
        "1",                        # one turn per call
        "",                         # no seeds
    ])
    plan = ask_plan(q, [audio])
    assert (plan.llm, plan.llm_device) == (str(export), "GPU")
    command = deid_command(plan)
    assert command[command.index("--llm") + 2:] == ["--llm-device", "GPU"]
    # The step is offered as available, and named readably rather than by path.
    assert "no server" in q.asked[1][2]["choices"][1].title
    assert "OpenVINO/Qwen3-4B-int4-ov on GPU" in interview.llm_name(plan)


def test_ask_llm_falls_back_to_a_typed_name_when_nothing_is_found():
    q = Scripted(["gemma4:12b"])
    assert interview.ask_llm(q, [], None) == ("gemma4:12b", None)
    assert q.asked[0][0] == "text"  # a list with nothing on it would be silly


def test_ask_llm_can_take_an_export_directory_by_hand(tmp_path):
    (tmp_path / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
    q = Scripted(["export", str(tmp_path)])
    assert interview.ask_llm(q, [], "GPU") == (str(tmp_path.resolve()), "GPU")


def test_openvino_exports_skips_vision_language_exports(tmp_path, monkeypatch):
    text_only = tmp_path / "models--OpenVINO--Qwen3-4B-int4-ov" / "snapshots" / "a"
    vlm = tmp_path / "models--OpenVINO--Qwen3.5-4B-int4-ov" / "snapshots" / "b"
    text_only.mkdir(parents=True)
    vlm.mkdir(parents=True)
    (text_only / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
    (vlm / "openvino_language_model.xml").write_text("<net/>", encoding="utf-8")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_CACHE", str(tmp_path))
    assert interview.openvino_exports() == [text_only]
