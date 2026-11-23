#!/usr/bin/env python3
"""Transcribe interviews with several speaker setups and score each against its correction.

Put each interview's audio and its corrected Word document in one folder,
paired by name (``NB01.m4a`` with ``NB01.docx`` or ``NB01 korrigiert.docx``),
then run::

    uv run compare_setups.py FOLDER

Every interview is transcribed with Cohere once per setup:

- ``pyannote`` / ``nemotron``: that diarizer's speaker turns, as ``--speakers``;
- ``pyannote+bridge`` / ``nemotron+bridge``: the same with
  ``--bridge-interjections``;
- ``none``: no diarization (speaker-free word error rate only).

Each diarizer runs once per interview and is reused for both of its setups.
Finished setups are skipped on a rerun, so an interrupted run picks up where it
stopped; ``--score-only`` rescores without transcribing, for example after
fixing a corrected document.

Writes, under ``FOLDER/comparison`` (or ``-o``):

- ``<interview>/<setup>_transcript.txt`` (+ ``.json``, ``.suspects.json``):
  the raw transcripts, ready for ``transcript_to_docx.py``;
- ``summary.md`` and ``summary.csv``: one row per interview and setup, plus
  totals per setup. Counts and rates only, no transcript text.

Each raw transcript is first cut to the stretch it shares with the corrected
one, so small talk that was recorded but not corrected does not count.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

from console import force_utf8
from speaker_switch_eval import (
    Transcript,
    evaluate,
    rate,
    read_transcript,
    tokenize,
    trim_ends,
)

# setup name -> (diarizer or None, bridge interjections)
SETUPS = {
    "pyannote": ("pyannote", False),
    "pyannote+bridge": ("pyannote", True),
    "nemotron": ("nemotron", False),
    "nemotron+bridge": ("nemotron", True),
    "none": (None, False),
}
AUDIO_SUFFIXES = {".m4a", ".mp3", ".wav", ".mp4", ".mov", ".flac", ".ogg", ".aac", ".webm"}
OUTPUT_FOLDER = "comparison"


# --- Finding the files ---------------------------------------------------------


def pair_files(folder: Path) -> tuple[list[tuple[Path, Path]], list[str]]:
    """``(audio, corrected .docx)`` pairs in ``folder``, and a problem per unpaired file.

    The corrected document is ``<audio name>.docx``, or else the one document
    whose name starts with the audio file's name.
    """
    files = sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith(("~$", ".")))
    audio = [p for p in files if p.suffix.lower() in AUDIO_SUFFIXES]
    documents = [p for p in files if p.suffix.lower() == ".docx"]
    pairs, problems, used = [], [], set()
    ambiguous: set[Path] = set()
    for track in audio:
        exact = [d for d in documents if d.stem == track.stem]
        prefixed = [d for d in documents if d.stem.casefold().startswith(track.stem.casefold())]
        matches = exact or prefixed
        if len(matches) == 1:
            pairs.append((track, matches[0]))
            used.add(matches[0])
        elif not matches:
            problems.append(f"{track.name}: no corrected document named {track.stem}….docx")
        else:
            ambiguous.update(matches)
            names = ", ".join(d.name for d in matches)
            problems.append(f"{track.name}: several possible corrected documents ({names})")
    for document in documents:
        if document not in used and document not in ambiguous:
            problems.append(f"{document.name}: no audio file with a matching name")
    return pairs, problems


def setup_file(setup: str) -> str:
    return setup.replace("+", "_")


def transcript_path(interview_dir: Path, setup: str) -> Path:
    return interview_dir / f"{setup_file(setup)}_transcript.txt"


# --- Transcribing --------------------------------------------------------------


class Runner:
    """Loads Cohere once and transcribes interviews with the chosen setups."""

    def __init__(self, speakers: int | None):
        self.speakers = speakers
        self._transcriber = None

    @property
    def transcriber(self):
        if self._transcriber is None:
            from cohere_engine import COHERE_MODEL, CohereTranscriber
            from hf_transcribe import select_device

            device, dtype = select_device("auto")
            print(f"Loading {COHERE_MODEL} on {device} ({dtype})...", flush=True)
            self._transcriber = CohereTranscriber(COHERE_MODEL, device, dtype)
        return self._transcriber

    def diarize(self, audio, interview_dir: Path, diarizer: str):
        """Speaker intervals, from the cache in ``interview_dir`` when there is one."""
        import diarization
        from diarization import Interval

        cache = interview_dir / f"diarization_{diarizer}.json"
        if cache.is_file():
            data = json.loads(cache.read_text(encoding="utf-8"))
        else:
            started = time.perf_counter()
            exclusive, regular = diarization.run_diarization(
                audio, self.speakers, diarization.choose_diarization_device("auto"), diarizer
            )
            data = {
                "model": diarization.DIARIZERS[diarizer],
                "seconds": round(time.perf_counter() - started, 1),
                "exclusive": [asdict(i) for i in exclusive],
                "regular": [asdict(i) for i in regular],
            }
            cache.write_text(json.dumps(data, indent=1), encoding="utf-8")
        return (
            [Interval(**i) for i in data["exclusive"]],
            [Interval(**i) for i in data["regular"]],
            data["seconds"],
        )

    def run(self, audio_path: Path, interview_dir: Path, setups: list[str], force: bool) -> None:
        import diarization
        from hf_transcribe import SAMPLE_RATE, decode_audio
        from transcribe import cohere_speaker_words

        todo = [s for s in setups if force or not transcript_path(interview_dir, s).is_file()]
        if not todo:
            print(f"{audio_path.name}: all setups already transcribed")
            return
        interview_dir.mkdir(parents=True, exist_ok=True)
        audio = decode_audio(audio_path)
        duration = len(audio) / SAMPLE_RATE
        timings_path = interview_dir / "timings.json"
        timings = json.loads(timings_path.read_text()) if timings_path.is_file() else {}
        for setup in todo:
            diarizer, bridge = SETUPS[setup]
            print(f"\n=== {audio_path.name}: {setup}", flush=True)
            transcriber = self.transcriber
            transcriber.suspects = []
            started = time.perf_counter()
            path = transcript_path(interview_dir, setup)
            if diarizer is None:
                timed = transcriber.transcribe_span(audio, 0.0, duration, "de")
                path.write_text(" ".join(text for text, _, _ in timed) + "\n", encoding="utf-8")
                diarization_seconds = 0.0
            else:
                exclusive, regular, diarization_seconds = self.diarize(
                    audio, interview_dir, diarizer
                )
                started = time.perf_counter()
                words = cohere_speaker_words(
                    transcriber, audio, exclusive, "de", {}, bridge=bridge
                )
                turns = diarization.merge_turns(words)
                path.write_text(diarization.render_txt(turns) + "\n", encoding="utf-8")
                metadata = {
                    "input_file": audio_path.name,
                    "duration_seconds": duration,
                    "setup": setup,
                    "diarization_model": diarization.DIARIZERS[diarizer],
                    "bridge_interjections": bridge,
                    "suspect_spans": [asdict(s) for s in transcriber.suspects],
                }
                path.with_suffix(".json").write_text(
                    diarization.render_json(metadata, words, turns, exclusive, regular),
                    encoding="utf-8",
                )
            path.with_suffix(".suspects.json").write_text(
                json.dumps(
                    {"suspects": [asdict(s) for s in transcriber.suspects]},
                    ensure_ascii=False, indent=2,
                ),
                encoding="utf-8",
            )
            timings[setup] = {
                "audio_seconds": round(duration, 1),
                "diarization_seconds": diarization_seconds,
                "transcription_seconds": round(time.perf_counter() - started, 1),
                "flagged": len(transcriber.suspects),
            }
            timings_path.write_text(json.dumps(timings, indent=1), encoding="utf-8")
            print(f"✓ {path}", flush=True)


# --- Scoring -------------------------------------------------------------------


def read_raw(path: Path, setup: str) -> Transcript:
    if SETUPS[setup][0] is None:
        words = tokenize(path.read_text(encoding="utf-8"))
        return Transcript(words, ["any"] * len(words))
    return read_transcript(path)


def score(interview: str, interview_dir: Path, corrected: Transcript, setup: str) -> dict | None:
    """One summary row: counts for ``setup`` against the corrected transcript."""
    path = transcript_path(interview_dir, setup)
    if not path.is_file():
        return None
    raw = read_raw(path, setup)
    speakerless = SETUPS[setup][0] is None
    reference = (
        Transcript(corrected.words, ["any"] * len(corrected.words), corrected.stray_paragraphs)
        if speakerless else corrected
    )
    raw, reference, trimmed = trim_ends(raw, reference)
    result = evaluate(raw, reference)
    timings_path = interview_dir / "timings.json"
    timing = (json.loads(timings_path.read_text()) if timings_path.is_file() else {}).get(setup, {})
    words, changes = result["words"], result["speaker_changes"]
    errors = words["substituted"] + words["missing_from_raw"] + words["only_in_raw"]
    row = {
        "interview": interview,
        "setup": setup,
        "reference_words": words["reference"],
        "errors": errors,
        "substituted": words["substituted"],
        "missing_from_raw": words["missing_from_raw"],
        "only_in_raw": words["only_in_raw"],
        "lost_stretches": result["lost_stretches"]["count"],
        "lost_words": result["lost_stretches"]["words"],
        "inserted_stretches": result["inserted_stretches"]["count"],
        "inserted_words": result["inserted_stretches"]["words"],
        "trimmed_raw_words": trimmed["raw_start"] + trimmed["raw_end"],
        "trimmed_reference_words": trimmed["reference_start"] + trimmed["reference_end"],
        "flagged_short_turns": timing.get("flagged"),
        "audio_minutes": round(timing["audio_seconds"] / 60, 1) if timing else None,
        "run_minutes": (
            round((timing["diarization_seconds"] + timing["transcription_seconds"]) / 60, 1)
            if timing else None
        ),
    }
    if not speakerless:
        near, away, everything = result["near_change"], result["away_from_change"], result["all"]
        short = result["short_turns_reference"]
        row.update({
            "near_words": near["reference_words"],
            "near_errors": near["errors"],
            "away_words": away["reference_words"],
            "away_errors": away["errors"],
            "aligned_words": everything["aligned_words"],
            "wrong_speaker": everything["wrong_speaker"],
            "changes_reference": changes["reference"],
            "changes_exact": changes["exact"],
            "changes_shifted": changes["shifted"],
            "changes_missed": changes["missed"],
            "changes_added": changes["added"],
            "short_turns": short["count"],
            "short_turns_found": short["found_in_other"],
        })
    return row


SUMMED = [
    "reference_words", "errors", "substituted", "missing_from_raw", "only_in_raw",
    "lost_stretches", "lost_words", "inserted_stretches", "inserted_words",
    "trimmed_raw_words", "trimmed_reference_words", "flagged_short_turns",
    "audio_minutes", "run_minutes", "near_words", "near_errors", "away_words",
    "away_errors", "aligned_words", "wrong_speaker", "changes_reference", "changes_exact",
    "changes_shifted", "changes_missed", "changes_added", "short_turns", "short_turns_found",
]


def totals(rows: list[dict], setups: list[str]) -> list[dict]:
    """One row per setup with every count summed over the interviews."""
    result = []
    for setup in setups:
        mine = [r for r in rows if r["setup"] == setup]
        if not mine:
            continue
        total = {"interview": f"all ({len(mine)})", "setup": setup}
        for key in SUMMED:
            values = [r.get(key) for r in mine]
            if any(v is not None for v in values):
                total[key] = round(sum(v or 0 for v in values), 1)
        result.append(total)
    return result


def with_rates(row: dict) -> dict:
    row = dict(row)
    row["wer"] = rate(row["errors"], row["reference_words"])
    if "near_words" in row:
        row["wer_near_change"] = rate(row["near_errors"], row["near_words"])
        row["wer_away_from_change"] = rate(row["away_errors"], row["away_words"])
        row["wrong_speaker_rate"] = rate(row["wrong_speaker"], row["aligned_words"])
    return row


def pct(value) -> str:
    return "–" if value is None else f"{value * 100:.1f} %"


def markdown(rows: list[dict], total_rows: list[dict]) -> str:
    header = (
        "| Interview | Setup | Words | WER | near change | away | wrong speaker "
        "| changes ok / shifted / missing / extra | short turns found "
        "| lost (words) | inserted (words) | flagged | trimmed raw | run min |"
    )
    lines = [header, "|" + "|".join("---" for _ in range(header.count("|") - 1)) + "|"]
    for row in [*rows, *total_rows]:
        r = with_rates(row)
        speakers = "near_words" in r
        lines.append("| " + " | ".join([
            r["interview"],
            r["setup"],
            str(r["reference_words"]),
            pct(r["wer"]),
            pct(r.get("wer_near_change")) if speakers else "–",
            pct(r.get("wer_away_from_change")) if speakers else "–",
            f"{r['wrong_speaker']} ({pct(r['wrong_speaker_rate'])})" if speakers else "–",
            (
                f"{r['changes_exact']} / {r['changes_shifted']} / {r['changes_missed']} / "
                f"{r['changes_added']} of {r['changes_reference']}"
            ) if speakers else "–",
            f"{r['short_turns_found']} of {r['short_turns']}" if speakers else "–",
            f"{r['lost_stretches']} ({r['lost_words']})",
            f"{r['inserted_stretches']} ({r['inserted_words']})",
            "–" if r.get("flagged_short_turns") is None else str(r["flagged_short_turns"]),
            str(r["trimmed_raw_words"]),
            "–" if r.get("run_minutes") is None else str(r["run_minutes"]),
        ]) + " |")
    return "\n".join(lines)


NOTES = """\
How to read this (generated by compare_setups.py; counts only, no transcript text):

- WER: word error rate against the corrected transcript, lowercased, without
  punctuation or notes such as *lacht*; numbers are not folded (80 ≠ achtzig).
  The corrected transcripts were edited from one earlier raw transcript, so they
  lean towards its wording, and fillers nobody typed count against the setups
  that hear them.
- near change / away: WER within 5 words of a speaker change, and further away.
- wrong speaker: correctly heard words under the other speaker.
- changes: speaker changes of the corrected transcript found in the same place,
  shifted by up to 5 words, or missing; extra = changes only in the raw transcript
  (often "Mhm" turns the correction left out).
- short turns found: corrected turns of up to 3 words found under the same speaker.
- lost: stretches of 5+ corrected words missing from the raw transcript (words in
  brackets); inserted: stretches of 2+ raw words the correction does not have.
- flagged: very short turns marked for checking in the Word document.
- trimmed raw: raw words at the start or end with no counterpart in the correction.
"""


def write_summary(out: Path, rows: list[dict], setups: list[str]) -> str:
    total_rows = totals(rows, setups)
    table = markdown(rows, total_rows)
    (out / "summary.md").write_text(
        f"# Setup comparison\n\n{table}\n\n{NOTES}", encoding="utf-8"
    )
    fields = ["interview", "setup", "wer", "wer_near_change", "wer_away_from_change",
              "wrong_speaker_rate", *SUMMED]
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in [*rows, *total_rows]:
            writer.writerow(with_rates(row))
    return table


# --- Command line --------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Transcribe interviews with several speaker setups and score each "
        "against its corrected Word document. Summaries hold counts only."
    )
    parser.add_argument("folder", type=Path, help="Folder with audio files and corrected .docx files")
    parser.add_argument(
        "--setups", nargs="+", choices=list(SETUPS), default=list(SETUPS),
        help="Setups to run (default: all five)",
    )
    parser.add_argument(
        "-o", "--output", type=Path,
        help=f"Where to write transcripts and summaries (default: FOLDER/{OUTPUT_FOLDER})",
    )
    parser.add_argument(
        "--speakers", default="2",
        help="Number of speakers, or 'auto' (default: 2)",
    )
    parser.add_argument("--score-only", action="store_true", help="Rescore without transcribing")
    parser.add_argument(
        "--force", action="store_true", help="Transcribe again even where a transcript exists"
    )
    force_utf8()  # before argparse, which prints help and errors
    args = parser.parse_args()

    if not args.folder.is_dir():
        parser.error(f"not a folder: {args.folder}")
    pairs, problems = pair_files(args.folder)
    for problem in problems:
        print(f"⚠ {problem}", file=sys.stderr)
    if not pairs:
        parser.error("no audio file with a corrected document found")
    out = args.output or args.folder / OUTPUT_FOLDER
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(pairs)} interview(s): " + ", ".join(a.stem for a, _ in pairs))

    if not args.score_only:
        from interview import read_dotenv

        for key, value in read_dotenv(Path(__file__).with_name(".env")).items():
            os.environ.setdefault(key, value)
        speakers = None if args.speakers == "auto" else int(args.speakers)
        runner = Runner(speakers)
        for audio, _ in pairs:
            runner.run(audio, out / audio.stem, args.setups, args.force)

    rows = []
    for audio, document in pairs:
        corrected = read_transcript(document)
        if not corrected.words:
            print(f"⚠ {document.name}: no speaker turns found; skipped", file=sys.stderr)
            continue
        for setup in args.setups:
            row = score(audio.stem, out / audio.stem, corrected, setup)
            if row is None:
                print(f"⚠ {audio.stem}: no {setup} transcript yet", file=sys.stderr)
            else:
                rows.append(row)
    if not rows:
        print("Nothing to score yet.")
        return 1
    print("\n" + write_summary(out, rows, args.setups))
    print(f"\n✓ {out / 'summary.md'}\n✓ {out / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
