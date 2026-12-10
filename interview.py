"""Interactive entry point: interview audio to Word documents, with name flags.

Asks for the files, the steps to run (transcription, de-identification flags,
LLM check, Word document) and, once the transcripts exist, a display name for
each speaker. It then runs the same commands documented in the README, so each
step can still be rerun by hand:

    uv run interview.py
    uv run interview.py --dry-run    # ask everything, print the commands, run nothing

Several interviews can be processed together; de-identification then sees all
transcripts at once, so a name caught in one is flagged in every one.
"""

from __future__ import annotations

import argparse
import os
import platform
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from capabilities import (
    can_run_cohere2,
    has_nemotron3_diarization,
    mlx_audio_available,
)
from console import force_utf8

HERE = Path(__file__).resolve().parent
TRANSCRIPT_SUFFIX = "_transcript.txt"
DEFAULT_SPEAKER_NAMES = {"SPEAKER_00": "Interviewerin", "SPEAKER_01": "Befragte"}
# Local servers pi may list in models.json, in order of preference: Strata on the
# GPU box, Unsloth Studio (Nemotron 3.5 Bolt E4B, small enough for the 24 GB Mac)
# otherwise. The first one listed is the default. Gemma 4 12B in Studio still
# works with --llm; it is no longer offered.
LOCAL_MODELS = ("swift-iq2_xs", "unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF:UD-Q4_K_XL")
OLLAMA_MODEL = "gemma4:12b"
SAMPLE_TURNS = 2
SAMPLE_CHARS = 110


@dataclass
class Plan:
    """Everything the wizard asked; turned into commands by the functions below."""

    audio: list[Path] = field(default_factory=list)       # to transcribe
    transcripts: list[Path] = field(default_factory=list)  # every transcript, in order
    engine: str = field(default_factory=lambda: default_engine())
    speakers: str = "2"
    diarizer: str = field(default_factory=lambda: default_diarizer())
    language: str = "de"
    device: str = "auto"
    flag_names: bool = True
    llm: str | None = None
    llm_turns: int = 1
    llm_context: int = 8192
    seeds: Path | None = None
    threshold: float = 0.5
    word: bool = True
    no_timestamps: bool = False
    speaker_names: dict[Path, dict[str, str]] = field(default_factory=dict)


def apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() == "arm64"


def cohere2_available() -> bool:
    """Whether the installed transformers and torchaudio support Cohere 2.0.

    A capability check rather than a platform check: a Windows or Linux box with
    transformers 5.27+ and torchaudio can run Cohere 2.0 just like the Mac.
    Windows gets torchaudio from the cuda extra, so a plain `uv sync` there falls
    back to the Swiss fine-tune of Cohere 1.
    """
    return can_run_cohere2()


def default_engine() -> str:
    """Cohere Transcribe 2.0 where the installed transformers supports it (decided
    2026-12-08 by spot-checking three real interviews against corrected transcripts;
    mds/OPEN_POINTS.md, section I). Elsewhere, the Swiss fine-tune of Cohere 1."""
    return "cohere2" if cohere2_available() else "cohere"


def default_diarizer() -> str:
    """Same as ``diarization.DEFAULT_DIARIZER``, without importing torch for the wizard.

    Nemotron is available through MLX on Apple Silicon or through transformers
    wherever ``nemotron3_diarization`` exists. Otherwise pyannote Community-1.
    """
    has_nemotron = (apple_silicon() and mlx_audio_available()) or has_nemotron3_diarization()
    return "nemotron" if has_nemotron else "pyannote"


def script(name: str) -> list[str]:
    """Run a project script with this interpreter, so it uses this environment."""
    return [sys.executable, str(HERE / name)]


def transcript_for(audio: Path) -> Path:
    """Where transcribe.py writes the speaker-labelled .txt for ``audio``."""
    return audio.with_name(f"{audio.stem}{TRANSCRIPT_SUFFIX}")


def flags_for(transcript: Path) -> Path:
    """Where deid_flag.py writes the flags for ``transcript``."""
    return transcript.with_suffix(".flags.json")


def transcribe_command(plan: Plan, audio: Path) -> list[str]:
    command = script("transcribe.py") + [
        str(audio), "-e", plan.engine, "--speakers", plan.speakers, "-l", plan.language,
    ]
    command += ["--diarizer", plan.diarizer]
    if plan.device != "auto":
        command += ["-d", plan.device]
    return command


def deid_command(plan: Plan) -> list[str]:
    command = script("deid_flag.py") + [str(path) for path in plan.transcripts]
    if plan.llm:
        command += ["--llm", plan.llm]
        if plan.llm_turns != 1:
            command += ["--llm-turns", str(plan.llm_turns)]
        if plan.llm_context != 8192:
            command += ["--llm-context", str(plan.llm_context)]
    if plan.seeds:
        command += ["--seeds", str(plan.seeds)]
    if plan.threshold != 0.5:
        command += ["--threshold", str(plan.threshold)]
    return command


def docx_command(plan: Plan, transcript: Path) -> list[str]:
    command = script("transcript_to_docx.py") + [str(transcript)]
    if plan.flag_names:
        command += ["--flags", str(flags_for(transcript))]
    for label, name in plan.speaker_names.get(transcript, {}).items():
        if name:
            command += ["--speaker-name", f"{label}={name}"]
    if plan.no_timestamps:
        command.append("--no-timestamps")
    return command


def speaker_samples(transcript: Path) -> dict[str, list[str]]:
    """The first few turns of each speaker, in order of first appearance."""
    from transcript_to_docx import parse_transcript

    samples: dict[str, list[str]] = {}
    for turn in parse_transcript(transcript.read_text(encoding="utf-8")):
        lines = samples.setdefault(turn.speaker, [])
        if len(lines) < SAMPLE_TURNS:
            text = " ".join(turn.text.split())
            lines.append(text if len(text) <= SAMPLE_CHARS else text[:SAMPLE_CHARS - 1] + "…")
    return samples


def read_dotenv(path: Path) -> dict[str, str]:
    """KEY=value lines from ``.env`` (where HF_TOKEN is kept); comments ignored."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        values[key.strip()] = value.strip().strip("'\"")
    return values


def child_env() -> dict[str, str]:
    """This environment, plus anything in .env it does not already set."""
    env = dict(os.environ)
    for key, value in read_dotenv(HERE / ".env").items():
        env.setdefault(key, value)
    env.setdefault("PYTHONUTF8", "1")
    return env


def default_llm() -> str | None:
    """The first of LOCAL_MODELS that pi lists in models.json, else None."""
    from deid_llm import resolve_model

    for model in LOCAL_MODELS:
        try:
            if resolve_model(model):
                return model
        except (OSError, ValueError):  # unreadable models.json, or not on localhost
            continue
    return None


def positive_int(text: str) -> bool | str:
    return (text.strip().isdigit() and int(text) > 0) or "A positive whole number"


def clean_path(text: str) -> Path:
    """A path as typed or dropped into the terminal (quotes and ~ allowed)."""
    return Path(text.strip().strip("'\"")).expanduser()


# --- questions ---------------------------------------------------------------


def ask_files(q) -> list[Path]:
    files: list[Path] = []
    while True:
        prompt = "Audio or transcript file:" if not files else "Another file (Enter to finish):"
        answer = q.path(
            prompt,
            validate=lambda text: (not text.strip() and bool(files))
            or clean_path(text).is_file()
            or "Not a file",
        ).unsafe_ask()
        if not answer.strip():
            return files
        path = clean_path(answer).resolve()
        if path in files:
            print("  already added")
            continue
        files.append(path)


def ask_plan(q, files: list[Path]) -> Plan:
    plan = Plan()
    for path in files:
        if path.suffix.lower() == ".txt":
            plan.transcripts.append(path)
            continue
        existing = transcript_for(path)
        if existing.is_file() and not q.confirm(
            f"{existing.name} exists. Transcribe {path.name} again?", default=False
        ).unsafe_ask():
            plan.transcripts.append(existing)
            continue
        plan.audio.append(path)
        plan.transcripts.append(existing)

    llm = default_llm()
    choices = [
        q.Choice("Flag names for de-identification", value="flag", checked=True),
        q.Choice(
            f"LLM check of the flags ({llm or 'needs a local model'})",
            value="llm", checked=llm is not None,
        ),
        q.Choice("Word document", value="word", checked=True),
        q.Choice("Leave timestamps out of the Word document", value="no_ts"),
    ]
    if plan.audio:
        choices.insert(0, q.Choice(
            f"Transcribe {len(plan.audio)} audio file(s) with speaker labels",
            value="transcribe", checked=True,
        ))
    steps = q.checkbox("Steps (space toggles, Enter confirms):", choices=choices).unsafe_ask()

    if plan.audio and "transcribe" not in steps:
        missing = [p for p in plan.audio if not transcript_for(p).is_file()]
        if missing:
            raise SystemExit(f"No transcript yet for {missing[0].name}; keep transcription on.")
        plan.audio = []
    plan.flag_names = "flag" in steps
    plan.word = "word" in steps
    plan.no_timestamps = "no_ts" in steps

    if plan.audio:
        plan.engine = q.select(
            "Engine:",
            choices=[
                *([q.Choice("Cohere 2.0 (verbatim, recommended for interviews)", value="cohere2")]
                  if cohere2_available() else []),
                q.Choice(
                    "Cohere 1, Swiss German fine-tune"
                    + ("" if cohere2_available() else " (recommended for interviews)"),
                    value="cohere",
                ),
                q.Choice("Whisper Swiss German (hf)", value="hf"),
            ],
        ).unsafe_ask()
        plan.speakers = q.text(
            "Number of speakers (or auto):", default="2",
            validate=lambda t: t.strip() == "auto" or positive_int(t) is True
            or "A positive number or auto",
        ).unsafe_ask().strip()
        plan.language = q.text("Language:", default="de").unsafe_ask().strip() or "de"

    if plan.flag_names:
        if "llm" in steps:
            plan.llm = q.text(
                "LLM model (pi models.json or Ollama):", default=llm or OLLAMA_MODEL
            ).unsafe_ask().strip() or None
        if plan.llm:
            plan.llm_turns = int(q.text(
                "Turns per LLM call (1 = one call per turn; more = fewer, longer prompts):",
                default="1", validate=positive_int,
            ).unsafe_ask())
            if plan.llm_turns > 1:
                plan.llm_context = int(q.text(
                    "Context window of the LLM server, in tokens:", default="32768",
                    validate=positive_int,
                ).unsafe_ask())
        seeds = q.path(
            "Known names file (optional, Enter to skip):",
            validate=lambda t: not t.strip() or clean_path(t).is_file() or "Not a file",
        ).unsafe_ask()
        plan.seeds = clean_path(seeds).resolve() if seeds.strip() else None
    elif "llm" in steps:
        print("  LLM check skipped: it checks the name flags, which are off.")
    return plan


def ask_speaker_names(q, plan: Plan, dry_run: bool = False) -> None:
    for transcript in plan.transcripts:
        if dry_run and not transcript.is_file():
            continue  # not transcribed in a dry run
        samples = speaker_samples(transcript)
        if not samples:
            raise SystemExit(f"{transcript.name} has no speaker labels; transcribe with speakers.")
        print(f"\n{transcript.name}")
        names: dict[str, str] = {}
        for label, lines in samples.items():
            for line in lines:
                print(f"  {label}: {line}")
            names[label] = q.text(
                f"Name for {label} (Enter keeps the label):",
                default=DEFAULT_SPEAKER_NAMES.get(label, ""),
            ).unsafe_ask().strip()
        plan.speaker_names[transcript] = names


# --- running -----------------------------------------------------------------


def run(command: list[str], dry_run: bool) -> None:
    shown = [Path(command[1]).name, *command[2:]]
    print(f"\n→ {shlex.join(shown)}", flush=True)
    if dry_run:
        return
    result = subprocess.run(command, cwd=HERE, env=child_env())
    if result.returncode:
        raise SystemExit(f"✗ {shown[0]} failed (exit {result.returncode}); stopping here.")


def summary(plan: Plan) -> str:
    lines = []
    if plan.audio:
        lines.append(f"Transcribe ({plan.engine}, {plan.speakers} speakers, {plan.language}): "
                     + ", ".join(p.name for p in plan.audio))
    if plan.flag_names:
        lines.append(f"Flag names in {len(plan.transcripts)} transcript(s)"
                     + (f", LLM check with {plan.llm}" if plan.llm else ", no LLM check")
                     + (f" ({plan.llm_turns} turns per call)" if plan.llm and plan.llm_turns > 1
                        else "")
                     + (f", seeds {plan.seeds.name}" if plan.seeds else ""))
    if plan.word:
        lines.append("Word document per transcript"
                     + (" without timestamps" if plan.no_timestamps else ""))
    return "\n".join(f"  • {line}" for line in lines)


def main() -> int:
    force_utf8()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="Print the commands, run nothing")
    parser.add_argument(
        "--diarizer", choices=["pyannote", "nemotron"], default=default_diarizer(),
        help="Speaker model for transcription (default: nemotron wherever MLX or "
        "transformers can run it, pyannote where neither can)",
    )
    args = parser.parse_args()

    import questionary as q

    try:
        plan = ask_plan(q, ask_files(q))
        plan.diarizer = args.diarizer
        if not (plan.audio or plan.flag_names or plan.word):
            print("Nothing to do.")
            return 0
        print("\nPlan:\n" + summary(plan))
        if not q.confirm("Start?", default=True).unsafe_ask():
            return 0
        for audio in plan.audio:
            run(transcribe_command(plan, audio), args.dry_run)
        if plan.word:
            # Labels are numbered by first appearance, so name them after reading.
            ask_speaker_names(q, plan, args.dry_run)
        if plan.flag_names and plan.audio and not q.confirm(
            "Flag names now? Flags point at character positions, so correct the "
            ".txt first if needed; editing it afterwards invalidates them.",
            default=True,
        ).unsafe_ask():
            print("\nStopped after transcription. Once the .txt files are final, run "
                  "interview.py again and give it the _transcript.txt files.")
            return 0
        if plan.flag_names:
            if plan.llm and plan.audio:
                print(f"\nIf you closed the {plan.llm} server to free GPU memory for "
                      "transcription, start it again now. The LLM check waits for it "
                      "(Enter retries, s skips).")
            run(deid_command(plan), args.dry_run)
        if plan.word:
            for transcript in plan.transcripts:
                run(docx_command(plan, transcript), args.dry_run)
    except KeyboardInterrupt:
        print("\nCancelled.")
        return 130
    if not args.dry_run:
        print("\n✓ Done. Check each transcript against the audio before sharing it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
