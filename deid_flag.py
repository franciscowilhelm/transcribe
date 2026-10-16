#!/usr/bin/env python3
"""Flag names of persons, places and organizations in speaker-labelled transcripts.

The flags are suggestions for a human reviewer, who does the actual
de-identification. Recall matters more than precision, so detection runs in
three layers and keeps everything any layer finds:

1. GLiNER (``urchade/gliner_multi_pii-v1``) through Presidio, plus spaCy's
   German NER as a second opinion.
2. Every name found anywhere is searched for in all given transcripts, so a
   name caught once is flagged everywhere ("spread").
3. An optional seed list of names known in advance (participants, schools,
   towns), also searched for everywhere.

Occupations and dates are deliberately not flagged: the guideline keeps them.

Writes ``<input>.flags.json`` next to each transcript; render it into the Word
document with ``transcript_to_docx.py <input>.txt --flags <input>.flags.json``.
With ``--key`` it also scores the flags against an answer key (see
``tests/fixtures/deid_synthetic_interview_entities.tsv``).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from transcript_to_docx import Turn, parse_transcript

CATEGORIES = ("PERSON", "LOCATION", "ORGANIZATION")
# GLiNER takes free-text labels; several labels per category widen what it catches.
# Decoy labels give job titles, pronouns and dates somewhere better to go than
# "person": each span gets its single best label, and decoys are never requested.
GLINER_LABELS = {
    "person name": "PERSON",
    "first name": "PERSON",
    "last name": "PERSON",
    "nickname": "PERSON",
    "city": "LOCATION",
    "village": "LOCATION",
    "canton or region": "LOCATION",
    "country": "LOCATION",
    "street": "LOCATION",
    "organization name": "ORGANIZATION",
    "company name": "ORGANIZATION",
    "school name": "ORGANIZATION",
    "university": "ORGANIZATION",
    "hospital": "ORGANIZATION",
    "association": "ORGANIZATION",
    "job title": "DECOY",
    "pronoun": "DECOY",
    "date": "DECOY",
}
GLINER_MODEL = "urchade/gliner_multi_pii-v1"
SPACY_MODEL = "de_core_news_sm"


@dataclass
class Flag:
    turn: int
    start: int
    end: int
    category: str
    text: str
    score: float
    source: str  # "gliner", "spacy", "spread" or "seed"


def build_analyzer(threshold: float, use_spacy: bool):
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    from presidio_analyzer.predefined_recognizers import GLiNERRecognizer

    provider = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "de", "model_name": SPACY_MODEL}],
    })
    analyzer = AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=["de"])
    analyzer.registry.add_recognizer(GLiNERRecognizer(
        model_name=GLINER_MODEL,
        entity_mapping=GLINER_LABELS,
        flat_ner=True,
        multi_label=False,
        threshold=threshold,
        map_location="cpu",
        supported_language="de",
    ))
    if not use_spacy:
        analyzer.registry.remove_recognizer("SpacyRecognizer")
    return analyzer


def snap_to_words(text: str, start: int, end: int) -> tuple[int, int]:
    """Widen a span that starts or ends inside a word to the whole word."""
    while start > 0 and text[start - 1].isalnum():
        start -= 1
    while end < len(text) and text[end].isalnum():
        end += 1
    return start, end


def is_function_words(span: str, stop_words: set[str]) -> bool:
    """True for spans like "ich", "Sie" or "mein" that consist only of stop words."""
    words = re.findall(r"\w+", span.lower())
    return not words or all(word in stop_words for word in words)


def detect(turns: list[Turn], analyzer, threshold: float) -> list[Flag]:
    stop_words = analyzer.nlp_engine.nlp["de"].Defaults.stop_words
    flags = []
    for index, turn in enumerate(turns):
        results = analyzer.analyze(
            text=turn.text, language="de", entities=list(CATEGORIES), score_threshold=threshold
        )
        for result in results:
            start, end = snap_to_words(turn.text, result.start, result.end)
            if is_function_words(turn.text[start:end], stop_words):
                continue
            recognizer = result.recognition_metadata.get("recognizer_name", "")
            flags.append(Flag(
                index, start, end, result.entity_type,
                turn.text[start:end], round(result.score, 3),
                "gliner" if recognizer.startswith("GLiNER") else "spacy",
            ))
    return flags


def find_occurrences(text: str, form: str) -> list[tuple[int, int]]:
    """Whole-word, case-sensitive occurrences of ``form`` in ``text``."""
    pattern = re.compile(rf"(?<!\w){re.escape(form)}(?!\w)")
    return [(m.start(), m.end()) for m in pattern.finditer(text)]


def spreadable_forms(transcripts: list[list[Turn]], flags: list[list[Flag]], nlp) -> set[str]:
    """Detected forms that look like names rather than common nouns.

    A one-word hit such as "Schule" or "Rektor" stays flagged where it was found,
    but spreading it would flag every school and every rector. Only multi-word
    forms and words spaCy tags as a proper noun at least once are spread.
    """
    forms = set()
    for turns, transcript_flags in zip(transcripts, flags):
        docs = {}
        for flag in transcript_flags:
            form = flag.text.strip()
            if len(form) < 2 or not form[0].isupper() or form in forms:
                continue
            if len(form.split()) > 1:
                forms.add(form)
                continue
            doc = docs.get(flag.turn) or docs.setdefault(flag.turn, nlp(turns[flag.turn].text))
            span = doc.char_span(flag.start, flag.end, alignment_mode="expand")
            if span is not None and any(token.pos_ == "PROPN" for token in span):
                forms.add(form)
    return forms


def spread(
    transcripts: list[list[Turn]],
    flags: list[list[Flag]],
    seeds: dict[str, str],
    spreadable: set[str],
) -> list[list[Flag]]:
    """Flag every occurrence of every seeded name and every ``spreadable`` detected name."""
    forms: dict[str, tuple[str, str]] = {}
    for transcript_flags in flags:
        for flag in transcript_flags:
            form = flag.text.strip()
            if form in spreadable:
                forms.setdefault(form, (flag.category, "spread"))
    for form, category in seeds.items():
        forms[form] = (category, "seed")

    spread_flags = []
    for turns, transcript_flags in zip(transcripts, flags):
        result = list(transcript_flags)
        for index, turn in enumerate(turns):
            for form, (category, source) in forms.items():
                for start, end in find_occurrences(turn.text, form):
                    result.append(Flag(index, start, end, category, form, 1.0, source))
        spread_flags.append(merge(result))
    return spread_flags


def merge(flags: list[Flag]) -> list[Flag]:
    """Collapse overlapping flags into one span per turn, keeping the best-scored label."""
    merged: list[Flag] = []
    for flag in sorted(flags, key=lambda f: (f.turn, f.start, -f.end)):
        last = merged[-1] if merged else None
        if last and last.turn == flag.turn and flag.start < last.end:
            if flag.end > last.end:
                last.end = flag.end
            sources = set(last.source.split("+")) | set(flag.source.split("+"))
            if flag.score > last.score and flag.source not in ("spread", "seed"):
                last.category, last.score = flag.category, flag.score
            last.source = "+".join(sorted(sources))
        else:
            merged.append(Flag(**asdict(flag)))
    return merged


def finalize(turns: list[Turn], flags: list[Flag]) -> list[Flag]:
    for flag in flags:
        flag.text = turns[flag.turn].text[flag.start:flag.end]
    return flags


def read_seeds(path: Path) -> dict[str, str]:
    """One name per line, optionally ``CATEGORY<TAB>name``; ``#`` starts a comment."""
    seeds = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        category, separator, form = line.partition("\t")
        if not separator:
            category, form = "PERSON", line
        category = category.strip().upper()
        if category not in CATEGORIES:
            raise ValueError(f"seed category must be one of {', '.join(CATEGORIES)}: {line}")
        seeds[form.strip()] = category
    return seeds


def evaluate(turns: list[Turn], flags: list[Flag], key_path: Path) -> str:
    """Report recall per category and how often kept information (dates, jobs) got flagged."""
    with key_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    flagged = {}
    for flag in flags:
        flagged.setdefault(flag.turn, []).append((flag.start, flag.end))

    def covered(turn: int, start: int, end: int) -> bool:
        return any(s < end and start < e for s, e in flagged.get(turn, []))

    lines = []
    for category in (*CATEGORIES, "DATE", "OCCUPATION"):
        mentions = hits = 0
        entities: dict[str, bool] = {}
        missed, hit_forms = [], []
        for row in (r for r in rows if r["category"] == category):
            for index, turn in enumerate(turns):
                for start, end in find_occurrences(turn.text, row["surface_form"]):
                    mentions += 1
                    hit = covered(index, start, end)
                    hits += hit
                    entities[row["canonical"]] = entities.get(row["canonical"], False) or hit
                    bucket = hit_forms if hit else missed
                    if row["surface_form"] not in bucket:
                        bucket.append(row["surface_form"])
        if not mentions:
            continue
        found = sum(entities.values())
        if category in CATEGORIES:
            lines.append(
                f"{category:13} recall: mentions {hits}/{mentions} ({hits / mentions:.0%}), "
                f"entities {found}/{len(entities)} ({found / len(entities):.0%})"
            )
            if missed:
                lines.append(f"{'':13} missed: {', '.join(missed)}")
        else:
            lines.append(f"{category:13} wrongly flagged: {hits}/{mentions} mentions")
            if hit_forms:
                lines.append(f"{'':13} flagged: {', '.join(hit_forms)}")

    known = []
    for row in rows:
        for index, turn in enumerate(turns):
            known += [(index, s, e) for s, e in find_occurrences(turn.text, row["surface_form"])]
    unexpected = sorted({
        f.text for f in flags
        if not any(t == f.turn and s < f.end and f.start < e for t, s, e in known)
    })
    lines.append(f"{'NOT IN KEY':13} {len(unexpected)} flagged spans: {', '.join(unexpected)}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Flag person, place and organization names in transcribe.py --speakers transcripts."
    )
    parser.add_argument("inputs", type=Path, nargs="+", help="Speaker-labelled transcripts (.txt)")
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="Minimum model score for a flag; lower catches more (default: 0.5)",
    )
    parser.add_argument("--no-spacy", action="store_true", help="Use GLiNER only")
    parser.add_argument(
        "--no-spread", action="store_true",
        help="Don't search for detected names across all occurrences and transcripts",
    )
    parser.add_argument(
        "--seeds", type=Path,
        help="Known names to always flag: one per line, optionally CATEGORY<TAB>name",
    )
    parser.add_argument(
        "--key", type=Path,
        help="Answer key (.tsv) to score the flags against; needs a single input",
    )
    args = parser.parse_args()
    if args.key and len(args.inputs) != 1:
        parser.error("--key needs exactly one input transcript")

    try:
        transcripts = [parse_transcript(p.read_text(encoding="utf-8")) for p in args.inputs]
        seeds = read_seeds(args.seeds) if args.seeds else {}
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Loading {GLINER_MODEL}{'' if args.no_spacy else f' and {SPACY_MODEL}'}...", flush=True)
    analyzer = build_analyzer(args.threshold, not args.no_spacy)
    flags = []
    for path, turns in zip(args.inputs, transcripts):
        print(f"Detecting names in {path.name} ({len(turns)} turns)...", flush=True)
        flags.append(merge(detect(turns, analyzer, args.threshold)))
    if not args.no_spread or seeds:
        nlp = analyzer.nlp_engine.nlp["de"]
        spreadable = set() if args.no_spread else spreadable_forms(transcripts, flags, nlp)
        flags = spread(transcripts, flags, seeds, spreadable)

    for path, turns, transcript_flags in zip(args.inputs, transcripts, flags):
        transcript_flags = finalize(turns, transcript_flags)
        output = path.with_suffix(".flags.json")
        output.write_text(json.dumps({
            "transcript": path.name,
            "model": GLINER_MODEL,
            "threshold": args.threshold,
            "flags": [asdict(flag) for flag in transcript_flags],
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        counts = {c: sum(f.category == c for f in transcript_flags) for c in CATEGORIES}
        summary = ", ".join(f"{n} {c.lower()}" for c, n in counts.items())
        print(f"✓ {len(transcript_flags)} flags ({summary}) → {output}")
        if args.key:
            print(evaluate(turns, transcript_flags, args.key))
    return 0


if __name__ == "__main__":
    sys.exit(main())
