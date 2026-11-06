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
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from console import force_utf8

HERE = Path(__file__).resolve().parent
TRANSCRIPT_SUFFIX = "_transcript.txt"
DEFAULT_SPEAKER_NAMES = {"SPEAKER_00": "Interviewerin", "SPEAKER_01": "Befragte"}
STRATA_MODEL = "swift-iq2_xs"
OLLAMA_MODEL = "gemma4:12b"
SAMPLE_TURNS = 2
SAMPLE_CHARS = 110


@dataclass
class Plan:
    """Everything the wizard asked; turned into commands by the functions below."""

    audio: list[Path] = field(default_factory=list)       # to transcribe
    transcripts: list[Path] = field(default_factory=list)  # every transcript, in order
    engine: str = "cohere"
    speakers: str = "2"
    language: str = "de"
    device: str = "auto"
    flag_names: bool = True
    llm: str | None = None
    llm_device: str | None = None   # an OpenVINO device: in-process, no server
    llm_turns: int = 1
    llm_context: int = 8192
    seeds: Path | None = None
    threshold: float = 0.5
    word: bool = True
    no_timestamps: bool = False
    speaker_names: dict[Path, dict[str, str]] = field(default_factory=dict)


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
    if plan.device != "auto":
        command += ["-d", plan.device]
    return command


def deid_command(plan: Plan) -> list[str]:
    command = script("deid_flag.py") + [str(path) for path in plan.transcripts]
    if plan.llm:
        command += ["--llm", plan.llm]
        if plan.llm_device:
            command += ["--llm-device", plan.llm_device]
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


def openvino_device() -> str | None:
    """The best OpenVINO device here: the iGPU if there is one, else the CPU.

    The NPU is left out on purpose; its pipeline is static-shape and not the
    path deid_llm measures.
    """
    try:
        from deid_llm import openvino_devices

        available = openvino_devices()
    except (ImportError, ValueError):
        return None
    return next(
        (d for d in ("GPU", "CPU")
         if any(a == d or a.startswith(f"{d}.") for a in available)),
        None,
    )


def openvino_exports() -> list[Path]:
    """Text-only OpenVINO exports already in the Hugging Face cache.

    A vision-language export is passed over, because it is looked up by the
    same file deid_llm needs to run one in process.
    """
    try:
        from huggingface_hub.constants import HF_HUB_CACHE

        from deid_llm import OPENVINO_MODEL_FILE
    except ImportError:
        return []
    root = Path(HF_HUB_CACHE)
    if not root.is_dir():
        return []
    return sorted(
        x.parent for x in root.glob(f"models--*/snapshots/*/{OPENVINO_MODEL_FILE}")
    )


def local_llms(device: str | None = None) -> list[tuple[str, str, str | None]]:
    """The local LLMs this machine can offer, best first: (label, model, device).

    ``device`` is None for a server backend, and an OpenVINO device for the
    in-process one. An Ollama server cannot be discovered from here, so it
    stays the typed fallback in ``ask_llm``.
    """
    found: list[tuple[str, str, str | None]] = []
    try:
        from deid_llm import resolve_model

        if resolve_model(STRATA_MODEL):
            found.append((f"{STRATA_MODEL} on the Strata server", STRATA_MODEL, None))
    except (OSError, ValueError):
        pass
    if device:
        from deid_llm import openvino_label

        found += [
            (f"{openvino_label(export)} on this machine's {device}, no server",
             str(export), device)
            for export in openvino_exports()
        ]
    return found


def ask_llm(q, candidates, device: str | None) -> tuple[str | None, str | None]:
    """Which local LLM runs the check: (model, device); a None device is a server.

    With something found on this machine there is a real choice to make, so it
    is a list. With nothing found it stays the typed question it was, since an
    Ollama server is not discoverable from here.
    """
    from deid_llm import OPENVINO_MODEL_FILE

    choices = [q.Choice(label, value=(model, dev)) for label, model, dev in candidates]
    if device:
        choices.append(q.Choice(
            f"A local OpenVINO export on {device} (type the directory)", value="export"
        ))
    if not choices:
        typed = q.text(
            "LLM model (pi models.json or Ollama):", default=OLLAMA_MODEL
        ).unsafe_ask().strip()
        return typed or None, None
    choices.append(q.Choice("Another model name (Ollama)", value=None))
    picked = q.select("LLM for the check:", choices=choices).unsafe_ask()
    if picked == "export":
        typed = q.path(
            "OpenVINO export directory:",
            validate=lambda t: (not t.strip() and "A directory")
            or (clean_path(t) / OPENVINO_MODEL_FILE).is_file()
            or f"No {OPENVINO_MODEL_FILE} there",
        ).unsafe_ask()
        return str(clean_path(typed).resolve()), device
    if picked is None:
        typed = q.text("Ollama model:", default=OLLAMA_MODEL).unsafe_ask().strip()
        return typed or None, None
    return picked


def llm_name(plan: Plan) -> str:
    """How the chosen LLM is shown: an export path is long and says little."""
    if plan.llm and plan.llm_device:
        from deid_llm import openvino_label

        return f"{openvino_label(Path(plan.llm))} on {plan.llm_device}"
    return plan.llm or ""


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

    device = openvino_device()
    candidates = local_llms(device)
    offer = candidates[0][0] if candidates else (
        f"needs a local model; {device} is here for an OpenVINO export"
        if device else "needs a local model"
    )
    choices = [
        q.Choice("Flag names for de-identification", value="flag", checked=True),
        q.Choice(
            f"LLM check of the flags ({offer})",
            value="llm", checked=bool(candidates),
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
                q.Choice("Cohere (Swiss German, recommended for interviews)", value="cohere"),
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
            plan.llm, plan.llm_device = ask_llm(q, candidates, device)
        if plan.llm:
            plan.llm_turns = int(q.text(
                "Turns per LLM call (1 = one call per turn; more = fewer, longer prompts):",
                default="1", validate=positive_int,
            ).unsafe_ask())
            if plan.llm_turns > 1:
                plan.llm_context = int(q.text(
                    "Context window to pack batches into, in tokens:", default="32768",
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
                     + (f", LLM check with {llm_name(plan)}" if plan.llm
                        else ", no LLM check")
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
    args = parser.parse_args()

    import questionary as q

    try:
        plan = ask_plan(q, ask_files(q))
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
            if plan.llm and plan.audio and not plan.llm_device:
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
