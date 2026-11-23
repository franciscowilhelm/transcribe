#!/usr/bin/env python3
"""A blind listening list of spots where two speaker setups disagree, and its tally.

After ``compare_setups.py``, list a random sample of the places where two
setups (by default pyannote and Nemotron) wrote different words or gave words
to different speakers::

    uv run listening_list.py make ba_testing/full

This writes ``FOLDER/comparison/listening_list.docx``: per interview, every
speaker spot and 25 word spots drawn at random (``--sample``), in a table
with the time to listen from and the two versions as A and B. Which setup is A
is drawn at random for every spot, and the corrected transcript is not shown,
so neither the setup names nor the earlier correction steer what you hear.
Write A, B, beide (both right) or keine (neither) in the "Gehört" column, then::

    uv run listening_list.py tally ba_testing/full

prints, per interview and overall, how often each setup was right, split into
word and speaker spots, and by which version the corrected transcript had. The
key is in ``listening_list.key.json`` next to the document; the tally prints
counts only.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

from cohere_engine import BACKCHANNEL_WORDS
from compare_setups import OUTPUT_FOLDER, pair_files, setup_file
from console import force_utf8
from speaker_switch_eval import Transcript, align, map_speakers, read_transcript, tokenize

LIST_NAME = "listening_list.docx"
KEY_NAME = "listening_list.key.json"
CONTEXT_WORDS = 5
MERGE_WITHIN = 2  # differences this many matching words apart form one spot
LEAD_SECONDS = 5.0  # listen from this long before the estimated time
FILLERS = BACKCHANNEL_WORDS | {"äh", "ähm", "hm", "mhm", "mmh", "eh", "em"}
VERDICTS = {
    "a": "A", "b": "B", "beide": "both", "both": "both", "keine": "neither",
    "keiner": "neither", "neither": "neither", "none": "neither", "weder noch": "neither",
    "teils": "split", "split": "split",
}
SKIPPED = {"-", "–", "?", "x"}
OVERRIDES_NAME = "listening_list.overrides.json"


def read_verdict(text: str) -> str | None:
    """A, B, both, neither, split (each version partly right), "" for no answer, or None.

    Takes "A (glaube ich)" as A: a verdict followed by a remark.
    """
    text = text.strip().strip(".").strip()
    if not text or text in SKIPPED:
        return ""
    folded = text.casefold()
    if folded in VERDICTS:
        return VERDICTS[folded]
    head = folded.split(maxsplit=1)[0].strip(",;:")
    if head in ("a", "b") and len(folded) > 1 and not folded[1].isalnum():
        return head.upper()
    return None


@dataclass
class Timed:
    """A raw transcript as tokens, with each token's time and speaker."""

    tokens: list[str]
    times: list[float]
    speakers: list[str]

    def transcript(self) -> Transcript:
        return Transcript(self.tokens, self.speakers)


def read_timed(path: Path) -> Timed:
    data = json.loads(path.read_text(encoding="utf-8"))
    timed = Timed([], [], [])
    for word in data["words"]:
        for token in tokenize(word["text"]):
            timed.tokens.append(token)
            timed.times.append(float(word["start"]))
            timed.speakers.append(word["speaker"])
    return timed


@dataclass
class Spot:
    kind: str  # "words", "speaker" or "filler"
    start: float  # estimated time, seconds
    first: str  # the first setup's excerpt, differing words marked with **
    second: str
    reference_has: str  # "first", "second", "neither" or "unclear"


def mark(tokens: list[str], speakers: list[str], chosen: set[int], lo: int, hi: int) -> str:
    """Tokens ``lo:hi`` as text, ``**`` around differing ones, speaker labels at changes."""
    parts, previous = [], None
    for index in range(max(0, lo), min(len(tokens), hi)):
        if speakers[index] != previous:
            parts.append(f"[{speakers[index]}]")
            previous = speakers[index]
        token = tokens[index]
        parts.append(f"**{token}**" if index in chosen else token)
    return " ".join(parts)


def which_kept(
    reference: Transcript,
    first_to_ref: dict[int, int],
    first_speakers: list[str],
    second_speakers: list[str],
    first: Timed,
    second: Timed,
    a_span: tuple[int, int],
    b_span: tuple[int, int],
) -> str:
    """Whose version the corrected transcript has at a spot.

    "first" or "second"; "neither" if the correction differs from both; and
    "unclear" if the words right next to the spot are not in the correction.
    """
    a_lo, a_hi = a_span
    b_lo, b_hi = b_span
    before, after = first_to_ref.get(a_lo - 1), first_to_ref.get(a_hi)
    if a_lo == 0 or before is None or after is None or after <= before:
        return "unclear"
    correction = (reference.words[before + 1:after], reference.speakers[before + 1:after])
    first_ok = (first.tokens[a_lo:a_hi], first_speakers[a_lo:a_hi]) == correction
    second_ok = (second.tokens[b_lo:b_hi], second_speakers[b_lo:b_hi]) == correction
    if first_ok and not second_ok:
        return "first"
    if second_ok and not first_ok:
        return "second"
    return "neither"


def find_spots(first: Timed, second: Timed, reference: Transcript) -> list[Spot]:
    """Every place where the two raw transcripts differ in words or in speaker."""
    # Speaker labels in terms of the corrected transcript, so both sides compare
    to_first = map_speakers(align(first.tokens, reference.words), first.transcript(), reference)
    to_second = map_speakers(align(second.tokens, reference.words), second.transcript(), reference)
    first_speakers = [to_first.get(s, "?") for s in first.speakers]
    second_speakers = [to_second.get(s, "?") for s in second.speakers]
    first_to_ref = {op.raw: op.ref for op in align(first.tokens, reference.words)
                    if op.kind == "match"}

    ops = align(first.tokens, second.tokens)  # "raw" = first setup, "ref" = second
    differing = [
        index for index, op in enumerate(ops)
        if op.kind != "match" or first_speakers[op.raw] != second_speakers[op.ref]
    ]
    groups: list[list[int]] = []
    for index in differing:
        if groups and index - groups[-1][-1] <= MERGE_WITHIN + 1:
            groups[-1].append(index)
        else:
            groups.append([index])

    spots = []
    for group in groups:
        span = ops[group[0]:group[-1] + 1]
        word_ops = [op for op in span if op.kind != "match"]
        a_idx = {op.raw for op in (ops[i] for i in group) if op.raw is not None}
        b_idx = {op.ref for op in (ops[i] for i in group) if op.ref is not None}
        a_at = [op.raw for op in span if op.raw is not None]
        b_at = [op.ref for op in span if op.ref is not None]
        if not a_at and not b_at:
            continue
        # neighbours give the place when one side has no words here
        a_lo = a_at[0] if a_at else next((o.raw for o in reversed(ops[:group[0]]) if o.raw is not None), 0) + 1
        b_lo = b_at[0] if b_at else next((o.ref for o in reversed(ops[:group[0]]) if o.ref is not None), 0) + 1
        a_hi = (a_at[-1] + 1) if a_at else a_lo
        b_hi = (b_at[-1] + 1) if b_at else b_lo
        times = [first.times[i] for i in a_at] + [second.times[i] for i in b_at]
        if not times:
            times = [first.times[min(a_lo, len(first.times) - 1)]]
        changed = [first.tokens[op.raw] for op in word_ops if op.raw is not None]
        changed += [second.tokens[op.ref] for op in word_ops if op.ref is not None]
        speaker_differs = len(word_ops) < len(group)
        if any(token not in FILLERS for token in changed):
            kind = "words"
        elif speaker_differs:
            kind = "speaker"  # possibly with a filler too
        else:
            kind = "filler"

        reference_has = which_kept(
            reference, first_to_ref, first_speakers, second_speakers, first, second,
            (a_lo, a_hi), (b_lo, b_hi),
        )
        spots.append(Spot(
            kind,
            min(times),
            mark(first.tokens, first_speakers, a_idx, a_lo - CONTEXT_WORDS, a_hi + CONTEXT_WORDS),
            mark(second.tokens, second_speakers, b_idx, b_lo - CONTEXT_WORDS, b_hi + CONTEXT_WORDS),
            reference_has,
        ))
    return spots


def clock(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def add_marked(paragraph, text: str) -> None:
    """Add ``text`` with ``**word**`` set in bold."""
    for number, piece in enumerate(text.split("**")):
        if piece:
            paragraph.add_run(piece).bold = number % 2 == 1


def make(folder: Path, first: str, second: str, sample: int, fillers: bool, seed: int) -> int:
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.shared import Cm, Pt

    out = folder / OUTPUT_FOLDER
    pairs, problems = pair_files(folder)
    for problem in problems:
        print(f"⚠ {problem}", file=sys.stderr)
    document = Document()
    section = document.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = section.page_height, section.page_width
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(section, side, Cm(1.5))
    document.styles["Normal"].font.size = Pt(10)
    document.add_heading("Hörliste", level=1)
    document.add_paragraph(
        "Je Stelle zwei Fassungen, A und B; abweichende Wörter fett, [Sprecher] bei jedem "
        "Wechsel. Ab der angegebenen Zeit hören (die Zeiten sind geschätzt, die Stelle "
        "kann bis etwa 15 s später kommen) und in «Gehört» eintragen: A, B, beide "
        "(beide richtig) oder keine. Satzzeichen und Gross-/Kleinschreibung zählen nicht. "
        "Bei Sprecher-Stellen geht es nur darum, wem die fetten Wörter gehören."
    )
    key: dict[str, dict] = {"first": first, "second": second, "spots": {}}
    total = 0
    for audio, corrected_path in pairs:
        interview = audio.stem
        paths = [out / interview / f"{setup_file(s)}_transcript.json" for s in (first, second)]
        if not all(p.is_file() for p in paths):
            print(f"⚠ {interview}: run compare_setups.py for {first} and {second} first",
                  file=sys.stderr)
            continue
        reference = read_transcript(corrected_path)
        spots = find_spots(read_timed(paths[0]), read_timed(paths[1]), reference)
        # Speaker spots are rare and the point of the comparison: all of them go in
        speaker_spots = [s for s in spots if s.kind == "speaker"]
        pool = [s for s in spots if s.kind == "words" or (fillers and s.kind == "filler")]
        rng = random.Random(f"{seed}:{interview}")
        drawn = rng.sample(pool, min(sample, len(pool))) if sample else pool
        chosen = sorted([*drawn, *speaker_spots], key=lambda s: s.start)
        counts = {k: sum(s.kind == k for s in spots) for k in ("words", "speaker", "filler")}
        print(f"{interview}: {len(spots)} spots ({counts['words']} words, "
              f"{counts['speaker']} speaker, {counts['filler']} filler only); "
              f"{len(chosen)} listed (every speaker spot, {len(drawn)} drawn)")
        document.add_heading(interview, level=2)
        table = document.add_table(rows=1, cols=6)
        table.style = "Table Grid"
        for cell, title in zip(table.rows[0].cells, ["Nr", "Ab", "Art", "A", "B", "Gehört"]):
            cell.text = title
            cell.paragraphs[0].runs[0].bold = True
        for number, spot in enumerate(chosen, start=1):
            spot_id = f"{interview}#{number}"
            a_is_first = rng.random() < 0.5
            a_text, b_text = (spot.first, spot.second) if a_is_first else (spot.second, spot.first)
            cells = table.add_row().cells
            cells[0].text = str(number)
            cells[1].text = clock(spot.start - LEAD_SECONDS)
            cells[2].text = {"words": "Wörter", "speaker": "Sprecher", "filler": "Füllwort"}[spot.kind]
            add_marked(cells[3].paragraphs[0], a_text)
            add_marked(cells[4].paragraphs[0], b_text)
            key["spots"][spot_id] = {
                "a": first if a_is_first else second,
                "b": second if a_is_first else first,
                "kind": spot.kind,
                "reference_has": {"first": first, "second": second}.get(
                    spot.reference_has, spot.reference_has),
            }
        widths = [Cm(1.0), Cm(1.8), Cm(2.0), Cm(9.5), Cm(9.5), Cm(2.2)]
        for row in table.rows:
            for cell, width in zip(row.cells, widths):
                cell.width = width
        total += len(chosen)
    if not total:
        print("Nothing to list.")
        return 1
    document_path = out / LIST_NAME
    key_path = out / KEY_NAME
    if document_path.exists() and not getattr(make, "overwrite", False):
        print(f"{document_path} exists; move it away or pass --overwrite (it may hold your verdicts)",
              file=sys.stderr)
        return 1
    document.save(document_path)
    key_path.write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"✓ {total} spots → {document_path}\n✓ key → {key_path}")
    return 0


def tally(folder: Path, list_path: Path | None = None) -> int:
    """Count the verdicts in the list.

    Answers the parser cannot read can be settled in ``listening_list.overrides.json``
    next to the key: ``{"NB01#4": {"verdict": "split", "note": "…"}}``.
    """
    from docx import Document

    out = folder / OUTPUT_FOLDER
    key = json.loads((out / KEY_NAME).read_text(encoding="utf-8"))
    first, second = key["first"], key["second"]
    overrides_path = out / OVERRIDES_NAME
    overrides = (
        json.loads(overrides_path.read_text(encoding="utf-8")) if overrides_path.is_file() else {}
    )
    document = Document(list_path or out / LIST_NAME)
    interviews = [p.text.strip() for p in document.paragraphs if p.style.name == "Heading 2"]
    results: list[dict] = []
    unreadable, skipped, remarks = [], 0, 0
    for interview, table in zip(interviews, document.tables):
        for row in table.rows[1:]:
            cells = [c.text.strip() for c in row.cells]
            spot_id = f"{interview}#{cells[0]}"
            entry = key["spots"].get(spot_id)
            if entry is None:
                continue
            if spot_id in overrides:
                verdict = overrides[spot_id]["verdict"]
            else:
                verdict = read_verdict(cells[5])
                if verdict and verdict in "AB" and len(cells[5].strip()) > 1:
                    remarks += 1
            if verdict is None:
                unreadable.append(f"{spot_id}")
                continue
            if verdict == "":
                skipped += cells[5].strip() != ""
                continue
            right = {"A": [entry["a"]], "B": [entry["b"]], "both": [first, second],
                     "neither": [], "split": None}[verdict]
            results.append({"interview": interview, "kind": entry["kind"],
                            "reference_has": entry["reference_has"], "right": right})
    if unreadable:
        print(f"⚠ answers not read (settle them in {OVERRIDES_NAME}): " + ", ".join(unreadable),
              file=sys.stderr)
    if skipped or remarks:
        print(f"Answered with '-' (not counted): {skipped}; A/B with a remark (counted): {remarks}\n")
    if not results:
        print("No verdicts yet.")
        return 1

    def line(label: str, chosen: list[dict]) -> str:
        n = len(chosen)
        only_first = sum(r["right"] == [first] for r in chosen)
        only_second = sum(r["right"] == [second] for r in chosen)
        both = sum(r["right"] is not None and len(r["right"]) == 2 for r in chosen)
        neither = sum(r["right"] == [] for r in chosen)
        split = sum(r["right"] is None for r in chosen)
        return (f"{label:34} {n:>4} {only_first:>8} {only_second:>8} {both:>6} {neither:>8} "
                f"{split:>6}")

    header = (f"{'':34} {'spots':>4} {first[:8]:>8} {second[:8]:>8} {'both':>6} {'neither':>8} "
              f"{'split':>6}")
    print(f"Who was right where {first} and {second} disagree (counts of spots)\n")
    print(header)
    groups = [("all", lambda r: True)]
    groups += [(f"  {kind} spots", lambda r, k=kind: r["kind"] == k)
               for kind in ("words", "speaker", "filler")]
    groups += [(f"  correction had {name}", lambda r, n=name: r["reference_has"] == n)
               for name in (first, second, "neither", "unclear")]
    for interview in [*dict.fromkeys(r["interview"] for r in results), None]:
        mine = [r for r in results if interview is None or r["interview"] == interview]
        print(f"\n{interview or 'All interviews'}")
        for label, keep in groups:
            chosen = [r for r in mine if keep(r)]
            if chosen:
                print(line(label, chosen))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Blind listening list of spots where two setups disagree, and its tally."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    make_parser = commands.add_parser("make", help="Write the listening list")
    make_parser.add_argument("folder", type=Path, help="The folder given to compare_setups.py")
    make_parser.add_argument("--first", default="pyannote", help="First setup (default: pyannote)")
    make_parser.add_argument("--second", default="nemotron", help="Second setup (default: nemotron)")
    make_parser.add_argument(
        "--sample", type=int, default=25,
        help="Word spots per interview, drawn at random, on top of every speaker spot "
        "(default: 25; 0 lists all)",
    )
    make_parser.add_argument(
        "--fillers", action="store_true",
        help="Include spots that differ only in fillers and backchannels (Mhm, also, ja)",
    )
    make_parser.add_argument("--seed", type=int, default=1, help="Random seed (default: 1)")
    make_parser.add_argument(
        "--overwrite", action="store_true", help="Replace an existing list (and its verdicts)"
    )
    tally_parser = commands.add_parser("tally", help="Count the verdicts in the list")
    tally_parser.add_argument("folder", type=Path, help="The folder given to compare_setups.py")
    tally_parser.add_argument(
        "--list", type=Path, help=f"The filled-in list (default: comparison/{LIST_NAME})"
    )
    force_utf8()
    args = parser.parse_args()
    if args.command == "make":
        make.overwrite = args.overwrite
        return make(args.folder, args.first, args.second, args.sample, args.fillers, args.seed)
    return tally(args.folder, args.list)


if __name__ == "__main__":
    sys.exit(main())
