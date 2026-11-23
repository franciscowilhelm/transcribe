#!/usr/bin/env python3
"""Measure how much of a transcript's correction work sits at speaker changes.

Compares a raw transcript with its corrected version. Both are either the Word
document from ``transcript_to_docx.py`` (edited or not) or the speaker-labelled
``.txt`` from ``transcribe.py --speakers``. The corrected version is the
reference.

The words of both versions are aligned across the whole interview, ignoring
speakers. From that alignment:

- word error rate, overall and by distance to the nearest speaker change;
- how many correctly heard words sit under the wrong speaker;
- how many speaker changes are in the right place, shifted, missed or added;
- what happened to short turns ("Mhm.", "Ja, genau.").

Only counts and rates are printed, never transcript text or speaker names, so
the output can be shared when the interviews cannot.

Words are compared lowercased, without punctuation, with ``ß`` as ``ss``.
Numbers are not folded: ``80`` against ``achtzig`` counts as an error.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import permutations
from pathlib import Path

from console import force_utf8
from extract_speaker import TIMESTAMP_PATTERN, WORD_PATTERN
from transcript_to_docx import SPEAKER_STYLE, TEXT_STYLE, parse_transcript


# Larger unmatched stretches are paired off in order instead of aligned exactly
MAX_GAP_CELLS = 4_000_000
DISTANCE_BINS = [(1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, None)]


@dataclass
class Transcript:
    words: list[str]
    speakers: list[str]  # speaker of each word
    stray_paragraphs: int = 0  # docx paragraphs outside the transcript styles


@dataclass
class Op:
    kind: str  # "match", "sub", "del" (missing from raw) or "ins" (only in raw)
    raw: int | None
    ref: int | None


# Transcriber notes such as *lacht*, [korrigiert den Namen] or (…), not speech
ANNOTATION_PATTERN = re.compile(r"\*[^*]*\*|\[[^\]]*\]|\((?:…|\.\.\.)\)")


def tokenize(text: str) -> list[str]:
    text = ANNOTATION_PATTERN.sub(" ", text)
    return [word.casefold() for word in WORD_PATTERN.findall(text)]


def from_paragraphs(paragraphs: list[tuple[str, str]], stray: int = 0) -> Transcript:
    """Build a transcript from ``(speaker, text)`` paragraphs."""
    transcript = Transcript([], [], stray)
    for speaker, text in paragraphs:
        tokens = tokenize(text)
        transcript.words += tokens
        transcript.speakers += [speaker] * len(tokens)
    return transcript


def read_docx(path: Path) -> Transcript:
    """Read a ``transcript_to_docx.py`` document, tolerating edits made in Word.

    Paragraphs before the first speaker heading (title, legends) and Word
    headings are skipped. A paragraph that lost its style counts as a speaker
    heading if it is exactly a speaker name used elsewhere in the document,
    otherwise as text of the current speaker; a speaker-styled paragraph that
    opens with a timestamp is text too.
    """
    from docx import Document

    rows = [
        (paragraph.style.name if paragraph.style is not None else "", paragraph.text.strip())
        for paragraph in Document(path).paragraphs
    ]
    rows = [
        (TEXT_STYLE if style == SPEAKER_STYLE and TIMESTAMP_PATTERN.match(text) else style, text)
        for style, text in rows
    ]
    names = {text.casefold() for style, text in rows if style == SPEAKER_STYLE and text}
    paragraphs: list[tuple[str, str]] = []
    current = None
    stray = 0
    for style, text in rows:
        if not text or style.startswith(("Heading", "Title")):
            continue
        if style == SPEAKER_STYLE or (style != TEXT_STYLE and text.casefold() in names):
            current = text.casefold()
        elif current is not None:
            stray += style != TEXT_STYLE
            match = TIMESTAMP_PATTERN.match(text)
            paragraphs.append((current, text[match.end():] if match else text))
    return from_paragraphs(paragraphs, stray)


def read_transcript(path: Path) -> Transcript:
    if path.suffix.lower() == ".docx":
        return read_docx(path)
    turns = parse_transcript(path.read_text(encoding="utf-8"))
    return from_paragraphs([(turn.name or turn.speaker, turn.text) for turn in turns])


def align_gap(raw: list[str], ref: list[str]) -> list[tuple[str, int | None, int | None]]:
    """Minimum-edit alignment of two short word lists, as ops with local indices."""
    rows, columns = len(raw), len(ref)
    if rows * columns > MAX_GAP_CELLS:
        paired = min(rows, columns)
        return (
            [("match" if raw[i] == ref[i] else "sub", i, i) for i in range(paired)]
            + [("ins", i, None) for i in range(paired, rows)]
            + [("del", None, j) for j in range(paired, columns)]
        )
    cost = [[0] * (columns + 1) for _ in range(rows + 1)]
    for i in range(1, rows + 1):
        cost[i][0] = i
    for j in range(1, columns + 1):
        cost[0][j] = j
    for i in range(1, rows + 1):
        for j in range(1, columns + 1):
            cost[i][j] = min(
                cost[i - 1][j - 1] + (raw[i - 1] != ref[j - 1]),
                cost[i - 1][j] + 1,
                cost[i][j - 1] + 1,
            )
    ops: list[tuple[str, int | None, int | None]] = []
    i, j = rows, columns
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (raw[i - 1] != ref[j - 1]):
            ops.append(("match" if raw[i - 1] == ref[j - 1] else "sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            ops.append(("ins", i - 1, None))
            i -= 1
        else:
            ops.append(("del", None, j - 1))
            j -= 1
    return ops[::-1]


def align(raw: list[str], ref: list[str]) -> list[Op]:
    """Align two word lists: shared runs anchor it, the gaps are aligned exactly."""
    ops: list[Op] = []
    blocks = SequenceMatcher(None, raw, ref, autojunk=False).get_matching_blocks()
    raw_at = ref_at = 0
    for block in blocks:
        for kind, i, j in align_gap(raw[raw_at:block.a], ref[ref_at:block.b]):
            ops.append(Op(
                kind,
                None if i is None else raw_at + i,
                None if j is None else ref_at + j,
            ))
        ops += [Op("match", block.a + k, block.b + k) for k in range(block.size)]
        raw_at, ref_at = block.a + block.size, block.b + block.size
    return ops


def map_speakers(ops: list[Op], raw: Transcript, ref: Transcript) -> dict[str, str]:
    """Match raw speaker labels to reference labels by the words they share."""
    shared: dict[tuple[str, str], int] = {}
    for op in ops:
        if op.kind == "match":
            pair = (raw.speakers[op.raw], ref.speakers[op.ref])
            shared[pair] = shared.get(pair, 0) + 1
    raw_labels = sorted(set(raw.speakers))
    ref_labels = sorted(set(ref.speakers))
    if len(raw_labels) <= 6 and len(ref_labels) <= 6:
        padded = ref_labels + [None] * max(0, len(raw_labels) - len(ref_labels))
        best = max(
            permutations(padded, len(raw_labels)),
            key=lambda choice: sum(shared.get(pair, 0) for pair in zip(raw_labels, choice)),
        )
        return {label: target for label, target in zip(raw_labels, best) if target is not None}
    mapping: dict[str, str] = {}
    for (raw_label, ref_label), _ in sorted(shared.items(), key=lambda item: -item[1]):
        if raw_label not in mapping and ref_label not in mapping.values():
            mapping[raw_label] = ref_label
    return mapping


def change_positions(speakers: list[str]) -> list[int]:
    """Indices of the words that open a new speaker's turn."""
    return [i for i in range(1, len(speakers)) if speakers[i] != speakers[i - 1]]


def change_distances(length: int, changes: list[int]) -> list[float]:
    """Each word's distance in words to the nearest speaker change (1 = next to it)."""
    distances = [float("inf")] * length
    for change in changes:
        for index in range(length):
            distance = index - change + 1 if index >= change else change - index
            distances[index] = min(distances[index], distance)
    return distances


def turn_runs(speakers: list[str]) -> list[tuple[int, int]]:
    """Word ranges ``(start, end)`` of each uninterrupted stretch by one speaker."""
    edges = [0, *change_positions(speakers), len(speakers)]
    return [(start, end) for start, end in zip(edges, edges[1:]) if end > start]


def rate(count: int, total: int) -> float | None:
    return count / total if total else None


def stretches(ops: list[Op], kind: str, minimum: int) -> dict:
    """Runs of at least ``minimum`` consecutive ops of ``kind``: how many, how many words."""
    runs, current = [], 0
    for op in [*ops, Op("end", None, None)]:
        if op.kind == kind:
            current += 1
            continue
        if current >= minimum:
            runs.append(current)
        current = 0
    return {"count": len(runs), "words": sum(runs)}


def trim_ends(raw: Transcript, ref: Transcript) -> tuple[Transcript, Transcript, dict]:
    """Drop words at either end that only one version has.

    Use it when one version covers more of the recording than the other, such
    as small talk that was transcribed but not corrected. Trimming stops at the
    first word both versions have, right or wrong, so errors at the ends still
    count.
    """
    ops = align(raw.words, ref.words)
    first = next((i for i, op in enumerate(ops) if op.kind in ("match", "sub")), len(ops))
    last = next((i for i in range(len(ops) - 1, -1, -1) if ops[i].kind in ("match", "sub")), -1)
    inside = ops[first:last + 1]
    raw_at = [op.raw for op in inside if op.raw is not None]
    ref_at = [op.ref for op in inside if op.ref is not None]
    r0, r1 = (raw_at[0], raw_at[-1] + 1) if raw_at else (0, 0)
    f0, f1 = (ref_at[0], ref_at[-1] + 1) if ref_at else (0, 0)

    def cut(t: Transcript, start: int, end: int) -> Transcript:
        return Transcript(t.words[start:end], t.speakers[start:end], t.stray_paragraphs)

    trimmed = {
        "raw_start": r0, "raw_end": len(raw.words) - r1,
        "reference_start": f0, "reference_end": len(ref.words) - f1,
    }
    return cut(raw, r0, r1), cut(ref, f0, f1), trimmed


def evaluate(raw: Transcript, ref: Transcript, near: int = 5, short: int = 3) -> dict:
    ops = align(raw.words, ref.words)
    mapping = map_speakers(ops, raw, ref)
    raw_speakers = [mapping.get(speaker, f"raw:{speaker}") for speaker in raw.speakers]
    raw_changes = change_positions(raw_speakers)
    ref_changes = change_positions(ref.speakers)
    raw_distance = change_distances(len(raw.words), raw_changes)
    ref_distance = change_distances(len(ref.words), ref_changes)

    # Distance of every op to the nearest speaker change in either version. A
    # word present in only one version takes the other side from its neighbours.
    distances: list[float] = []
    last_raw = last_ref = None
    for op in ops:
        sides = []
        for index, last, table in (
            (op.raw, last_raw, raw_distance), (op.ref, last_ref, ref_distance)
        ):
            if index is not None:
                sides.append(table[index])
            else:
                around = [i for i in (last, 0 if last is None else last + 1) if i is not None]
                sides += [table[i] for i in around if 0 <= i < len(table)]
        distances.append(min(sides, default=float("inf")))
        last_raw = op.raw if op.raw is not None else last_raw
        last_ref = op.ref if op.ref is not None else last_ref

    def zone(low: int, high: int | None) -> dict:
        chosen = [
            op for op, distance in zip(ops, distances)
            if distance >= low and (high is None or distance <= high)
        ]
        reference_words = sum(op.ref is not None for op in chosen)
        errors = sum(op.kind != "match" for op in chosen)
        aligned = [op for op in chosen if op.kind in ("match", "sub")]
        wrong = sum(raw_speakers[op.raw] != ref.speakers[op.ref] for op in aligned)
        return {
            "reference_words": reference_words,
            "errors": errors,
            "wer": rate(errors, reference_words),
            "aligned_words": len(aligned),
            "wrong_speaker": wrong,
            "wrong_speaker_rate": rate(wrong, len(aligned)),
        }

    counts = {kind: sum(op.kind == kind for op in ops) for kind in ("match", "sub", "del", "ins")}

    # Speaker changes, placed on the alignment so both versions share one scale
    raw_op = {op.raw: index for index, op in enumerate(ops) if op.raw is not None}
    ref_op = {op.ref: index for index, op in enumerate(ops) if op.ref is not None}
    raw_marks = [raw_op[change] for change in raw_changes]
    ref_marks = [ref_op[change] for change in ref_changes]

    def nearest(mark: int, others: list[int]) -> float:
        return min((abs(mark - other) for other in others), default=float("inf"))

    ref_offsets = [nearest(mark, raw_marks) for mark in ref_marks]
    changes = {
        "reference": len(ref_marks),
        "raw": len(raw_marks),
        "exact": sum(offset == 0 for offset in ref_offsets),
        "shifted": sum(0 < offset <= near for offset in ref_offsets),
        "missed": sum(offset > near for offset in ref_offsets),
        "added": sum(nearest(mark, ref_marks) > near for mark in raw_marks),
    }

    # Short turns: kept if any of their words is matched under the same speaker
    same_speaker_raw = {
        op.raw for op in ops
        if op.kind == "match" and raw_speakers[op.raw] == ref.speakers[op.ref]
    }
    same_speaker_ref = {
        op.ref for op in ops
        if op.kind == "match" and raw_speakers[op.raw] == ref.speakers[op.ref]
    }

    def short_turns(speakers: list[str], kept: set[int]) -> dict:
        runs = [(start, end) for start, end in turn_runs(speakers) if end - start <= short]
        found = sum(any(index in kept for index in range(start, end)) for start, end in runs)
        return {"count": len(runs), "found_in_other": found, "share": rate(found, len(runs))}

    return {
        "settings": {"near_words": near, "short_turn_words": short},
        "words": {
            "reference": len(ref.words),
            "raw": len(raw.words),
            "substituted": counts["sub"],
            "missing_from_raw": counts["del"],
            "only_in_raw": counts["ins"],
            "wer": rate(counts["sub"] + counts["del"] + counts["ins"], len(ref.words)),
        },
        "speakers": {
            "reference": len(set(ref.speakers)),
            "raw": len(set(raw.speakers)),
            "raw_without_counterpart": len(set(raw.speakers) - set(mapping)),
        },
        "all": zone(1, None),
        "near_change": zone(1, near),
        "away_from_change": zone(near + 1, None),
        "by_distance": [
            {"from": low, "to": high, **zone(low, high)} for low, high in DISTANCE_BINS
        ],
        "speaker_changes": changes,
        "turns": {"reference": len(turn_runs(ref.speakers)), "raw": len(turn_runs(raw_speakers))},
        "short_turns_reference": short_turns(ref.speakers, same_speaker_ref),
        "short_turns_raw": short_turns(raw_speakers, same_speaker_raw),
        "stray_paragraphs": {"reference": ref.stray_paragraphs, "raw": raw.stray_paragraphs},
        # 5+ corrected words in a row missing; 2+ raw words in a row not in the correction
        "lost_stretches": stretches(ops, "del", 5),
        "inserted_stretches": stretches(ops, "ins", 2),
    }


def percent(value: float | None) -> str:
    return "–" if value is None else f"{value * 100:.1f} %"


def report(result: dict) -> str:
    near = result["settings"]["near_words"]
    short = result["settings"]["short_turn_words"]
    words, changes = result["words"], result["speaker_changes"]
    close, away = result["near_change"], result["away_from_change"]
    lines = [
        f"Words: {words['reference']} corrected, {words['raw']} raw",
        f"Word error rate: {percent(words['wer'])} "
        f"({words['substituted']} replaced, {words['missing_from_raw']} missing from raw, "
        f"{words['only_in_raw']} only in raw)",
        "",
        f"Within {near} words of a speaker change: {percent(close['wer'])} "
        f"({close['errors']} errors, {close['reference_words']} words)",
        f"Further away:                      {percent(away['wer'])} "
        f"({away['errors']} errors, {away['reference_words']} words)",
        "",
        "Distance to speaker change    words   errors      WER   wrong speaker",
    ]
    for row in result["by_distance"]:
        if row["to"] is None:
            label = f"{row['from']}+"
        elif row["from"] == row["to"]:
            label = str(row["from"])
        else:
            label = f"{row['from']}–{row['to']}"
        lines.append(
            f"{label:>27} {row['reference_words']:>8} {row['errors']:>8} "
            f"{percent(row['wer']):>8} {percent(row['wrong_speaker_rate']):>15}"
        )
    everything = result["all"]
    lines += [
        "",
        f"Words under the wrong speaker: {everything['wrong_speaker']} of "
        f"{everything['aligned_words']} aligned ({percent(everything['wrong_speaker_rate'])}); "
        f"{close['wrong_speaker']} of them within {near} words of a change",
        "",
        f"Speaker changes: {changes['reference']} corrected, {changes['raw']} raw",
        f"  in the same place: {changes['exact']}",
        f"  shifted by up to {near} words: {changes['shifted']}",
        f"  missing from raw: {changes['missed']}",
        f"  only in raw: {changes['added']}",
        "",
        f"Turns of {short} words or fewer:",
        f"  corrected: {result['short_turns_reference']['count']}, of which "
        f"{result['short_turns_reference']['found_in_other']} are in raw under the same speaker",
        f"  raw: {result['short_turns_raw']['count']}, of which "
        f"{result['short_turns_raw']['found_in_other']} survive correction under the same speaker",
        "",
        f"Stretches of 5+ corrected words missing from raw: "
        f"{result['lost_stretches']['count']} ({result['lost_stretches']['words']} words)",
        f"Stretches of 2+ raw words not in the correction: "
        f"{result['inserted_stretches']['count']} ({result['inserted_stretches']['words']} words)",
    ]
    speakers = result["speakers"]
    if speakers["reference"] != speakers["raw"]:
        lines += ["", f"! Speakers: {speakers['reference']} corrected, {speakers['raw']} raw"]
    stray = result["stray_paragraphs"]
    if stray["reference"] or stray["raw"]:
        lines += [
            "",
            f"! Paragraphs without a transcript style, read as text of the current speaker: "
            f"{stray['reference']} corrected, {stray['raw']} raw",
        ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare a raw transcript with its corrected version and report how the "
            "errors relate to speaker changes. Prints counts only, no transcript text."
        )
    )
    parser.add_argument("raw", type=Path, help="Raw transcript (.docx or --speakers .txt)")
    parser.add_argument("corrected", type=Path, help="Corrected transcript (.docx or .txt)")
    parser.add_argument(
        "--near", type=int, default=5,
        help="Words on either side of a speaker change that count as near it (default: 5)",
    )
    parser.add_argument(
        "--short", type=int, default=3,
        help="Longest turn, in words, that counts as a short turn (default: 3)",
    )
    parser.add_argument(
        "--trim", action="store_true",
        help="Compare only the stretch both versions share (one covers more of the recording)",
    )
    parser.add_argument("--json", type=Path, help="Also write the numbers to this JSON file")
    force_utf8()  # before argparse, which prints help and errors
    args = parser.parse_args()

    transcripts = []
    for path in (args.raw, args.corrected):
        try:
            transcript = read_transcript(path)
        except Exception as error:  # python-docx raises several types for unreadable files
            parser.error(f"{path}: {error}")
        if not transcript.words:
            parser.error(f"no speaker turns found in {path}")
        transcripts.append(transcript)

    raw, ref = transcripts
    trimmed = None
    if args.trim:
        raw, ref, trimmed = trim_ends(raw, ref)
    result = evaluate(raw, ref, near=args.near, short=args.short)
    result["trimmed"] = trimmed
    print(report(result))
    if trimmed:
        print(
            f"\nTrimmed: {trimmed['raw_start']} + {trimmed['raw_end']} raw words, "
            f"{trimmed['reference_start']} + {trimmed['reference_end']} corrected words "
            "(start + end)"
        )
    if args.json:
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n✓ numbers → {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
