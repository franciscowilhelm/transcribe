#!/usr/bin/env python3
"""Flag names of persons, places and organizations in speaker-labelled transcripts.

The flags are suggestions for a human reviewer, who does the actual
de-identification. Recall matters more than precision, so detection runs in
layers and keeps everything any layer finds:

1. Two GLiNER models (``urchade/gliner_multi_pii-v1`` and
   ``fastino/gliner2.5-multi-v1``) through Presidio, plus spaCy's German NER.
2. Every name found anywhere is searched for in all given transcripts, so a
   name caught once is flagged everywhere ("spread").
3. An optional seed list of names known in advance (participants, schools,
   towns), also searched for everywhere.

With ``--llm`` a local LLM then drops the flags that are clearly not names,
such as job titles and generic nouns (see ``deid_llm.py``). The model name picks
the server: a model listed in pi's ``models.json`` (e.g. ``swift-iq2_xs`` on
Strata) is asked over its OpenAI-compatible endpoint, any other name goes to a
local Ollama server.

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
from functools import partial
from pathlib import Path

from console import force_utf8
from deid_llm import (
    DEFAULT_CONTEXT, DEFAULT_URL, OPENVINO_DEVICES, check_flags, keep, make_ask,
    wait_until_ready,
)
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
# GLiNER2 takes a description per label, which says what does *not* count.
GLINER2_LABELS = {
    "PERSON": "Vorname, Nachname oder Spitzname einer bestimmten Person; "
              "keine Berufsbezeichnung, keine Rolle, kein Pronomen",
    "LOCATION": "Name eines Ortes, einer Gemeinde, eines Quartiers, Kantons, Landes, "
                "Gewässers oder einer Strasse",
    "ORGANIZATION": "Eigenname oder Abkürzung einer Firma, Schule, Hochschule, Behörde, "
                    "eines Spitals oder Vereins; keine Gattungsbegriffe wie 'Schule'",
}
GLINER2_MODEL = "fastino/gliner2.5-multi-v1"
SPACY_MODEL = "de_core_news_sm"
DETECTORS = ("gliner", "gliner2", "spacy")
RECOGNIZER_SOURCES = {
    "GLiNERRecognizer": "gliner",
    "GLiNER2Recognizer": "gliner2",
    "SpacyRecognizer": "spacy",
}


@dataclass
class Flag:
    turn: int
    start: int
    end: int
    category: str
    text: str
    score: float
    source: str  # detectors joined by "+", or "spread" / "seed"
    verdict: str | None = None  # set by the LLM check: "name", "not_name" or "unsure"
    reason: str | None = None


def gliner2_recognizer(threshold: float):
    """Presidio recognizer around a local GLiNER2 model, chunked like Presidio's GLiNER one."""
    from gliner2 import AutoExtractor
    from presidio_analyzer import EntityRecognizer, RecognizerResult
    from presidio_analyzer.chunkers import CharacterBasedTextChunker

    class GLiNER2Recognizer(EntityRecognizer):
        def load(self) -> None:
            # from_pretrained runs the model locally; gliner2's API client is never used
            self.model = AutoExtractor.from_pretrained(GLINER2_MODEL)
            self.chunker = CharacterBasedTextChunker()

        def analyze(self, text, entities, nlp_artifacts=None):
            labels = {c: GLINER2_LABELS[c] for c in entities if c in GLINER2_LABELS}

            def predict(chunk: str) -> list:
                found = self.model.extract_entities(
                    chunk, labels, threshold=threshold,
                    include_confidence=True, include_spans=True,
                )["entities"]
                return [
                    RecognizerResult(category, hit["start"], hit["end"], hit["confidence"])
                    for category, hits in found.items()
                    for hit in hits
                ]

            return self.chunker.predict_with_chunking(text=text, predict_func=predict)

    return GLiNER2Recognizer(
        supported_entities=list(CATEGORIES), name="GLiNER2Recognizer", supported_language="de"
    )


def build_analyzer(threshold: float, detectors: set[str]):
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    from presidio_analyzer.predefined_recognizers import GLiNERRecognizer

    provider = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "de", "model_name": SPACY_MODEL}],
    })
    analyzer = AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=["de"])
    if "gliner" in detectors:
        analyzer.registry.add_recognizer(GLiNERRecognizer(
            model_name=GLINER_MODEL,
            entity_mapping=GLINER_LABELS,
            flat_ner=True,
            multi_label=False,
            threshold=threshold,
            map_location="cpu",
            supported_language="de",
        ))
    if "gliner2" in detectors:
        analyzer.registry.add_recognizer(gliner2_recognizer(threshold))
    if "spacy" not in detectors:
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
                RECOGNIZER_SOURCES.get(recognizer, recognizer),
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
    parser.add_argument(
        "--detectors", default=",".join(DETECTORS),
        help=f"Comma-separated detectors to combine (default: {','.join(DETECTORS)})",
    )
    parser.add_argument(
        "--no-spread", action="store_true",
        help="Don't search for detected names across all occurrences and transcripts",
    )
    parser.add_argument(
        "--seeds", type=Path,
        help="Known names to always flag: one per line, optionally CATEGORY<TAB>name",
    )
    parser.add_argument(
        "--llm", metavar="MODEL",
        help="Local LLM that drops flags that are clearly not names: a pi models.json "
             "model (e.g. swift-iq2_xs on Strata), an Ollama model (e.g. gemma4:12b), "
             "or, with --llm-device, a directory holding an OpenVINO export",
    )
    parser.add_argument(
        "--llm-device", metavar="DEVICE", type=str.upper, choices=OPENVINO_DEVICES,
        help=f"Run --llm in this process on one of this machine's OpenVINO devices "
             f"({', '.join(OPENVINO_DEVICES)}; GPU is the Intel iGPU) instead of asking "
             f"a server. --llm then names a directory holding an OpenVINO export",
    )
    parser.add_argument(
        "--llm-url", default=DEFAULT_URL,
        help=f"Ollama server, used when --llm is not in pi models.json; must be on this "
             f"machine (default: {DEFAULT_URL})",
    )
    parser.add_argument(
        "--llm-turns", type=int, default=1, metavar="N",
        help="Flagged turns per LLM call (default: 1). More turns per call means fewer "
             "prompts to read, which helps a server with slow prompt processing; "
             "raise --llm-context to match",
    )
    parser.add_argument(
        "--llm-context", type=int, default=DEFAULT_CONTEXT, metavar="TOKENS",
        help=f"Context window per LLM call; batches are packed to fit it, and Ollama "
             f"allocates it (default: {DEFAULT_CONTEXT}). Strata's is set on the server",
    )
    parser.add_argument(
        "--llm-wait", type=float, metavar="MINUTES",
        help="How long to wait for a stopped LLM server before going on without the "
             "check (default: until it is up or you skip, in a terminal; 30 otherwise)",
    )
    parser.add_argument(
        "--llm-think", action="store_true",
        help="Let the LLM reason before each verdict (about ten times slower)",
    )
    parser.add_argument(
        "--key", type=Path,
        help="Answer key (.tsv) to score the flags against; needs a single input",
    )
    force_utf8()  # before argparse, which prints help and errors
    args = parser.parse_args()
    if args.llm_turns < 1 or args.llm_context < 1024:
        parser.error("--llm-turns must be at least 1 and --llm-context at least 1024")
    if args.llm_device and not args.llm:
        parser.error("--llm-device needs --llm with the directory of an OpenVINO export")
    if args.key and len(args.inputs) != 1:
        parser.error("--key needs exactly one input transcript")
    detectors = {d.strip() for d in args.detectors.split(",") if d.strip()}
    if not detectors or detectors - set(DETECTORS):
        parser.error(f"--detectors takes a comma-separated subset of {','.join(DETECTORS)}")

    try:
        transcripts = [parse_transcript(p.read_text(encoding="utf-8")) for p in args.inputs]
        seeds = read_seeds(args.seeds) if args.seeds else {}
        ask = (make_ask(args.llm, args.llm_url, args.llm_think, args.llm_context,
                        args.llm_device)
               if args.llm else None)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if ask and (reason := ask.probe()) is not None:
        # Typical on a GPU box: the LLM server was closed to free VRAM for transcription.
        print(f"⚠ {ask.label} is not available yet ({reason}). Start it now; "
              "detection runs first, and the LLM check waits for it.", flush=True)
    wait = partial(
        wait_until_ready, max_wait=None if args.llm_wait is None else args.llm_wait * 60
    )

    print(f"Loading detectors: {', '.join(sorted(detectors))}...", flush=True)
    analyzer = build_analyzer(args.threshold, detectors)
    flags = []
    for path, turns in zip(args.inputs, transcripts):
        print(f"Detecting names in {path.name} ({len(turns)} turns)...", flush=True)
        flags.append(merge(detect(turns, analyzer, args.threshold)))
    if not args.no_spread or seeds:
        nlp = analyzer.nlp_engine.nlp["de"]
        spreadable = set() if args.no_spread else spreadable_forms(transcripts, flags, nlp)
        flags = spread(transcripts, flags, seeds, spreadable)
    # The detectors hold a few GB; free them before the LLM needs the memory
    del analyzer

    for path, turns, transcript_flags in zip(args.inputs, transcripts, flags):
        transcript_flags = finalize(turns, transcript_flags)
        dropped = []
        # Wait here, before announcing the check, so a skip is recorded as no check
        checked = bool(ask) and not ask.skipped and wait(ask, lambda m: print(m, flush=True))
        if checked:
            print(f"Checking {len(transcript_flags)} flags in {path.name} with {args.llm}...")
            check_flags(turns, transcript_flags, ask, progress=lambda m: print(m, flush=True),
                        wait=wait, turns_per_call=args.llm_turns, context=args.llm_context)
            dropped = [f for f in transcript_flags if not keep(f)]
            transcript_flags = [f for f in transcript_flags if keep(f)]
        output = path.with_suffix(".flags.json")
        output.write_text(json.dumps({
            "transcript": path.name,
            "detectors": sorted(detectors),
            "threshold": args.threshold,
            # None when the check was skipped because the server never came up
            "llm": args.llm if checked else None,
            "llm_incomplete": checked and ask.skipped,
            "flags": [asdict(flag) for flag in transcript_flags],
            # Kept for checking the LLM's judgement; the Word document ignores these
            "dropped": [asdict(flag) for flag in dropped],
        }, ensure_ascii=False, indent=1), encoding="utf-8")
        counts = {c: sum(f.category == c for f in transcript_flags) for c in CATEGORIES}
        summary = ", ".join(f"{n} {c.lower()}" for c, n in counts.items())
        if not ask:
            llm_note = ""
        elif not checked:
            llm_note = ", no LLM check (server not available), all flags kept"
        elif ask.skipped:
            llm_note = f", {len(dropped)} dropped by the LLM before it was skipped"
        else:
            llm_note = f", {len(dropped)} dropped by the LLM"
        print(f"✓ {len(transcript_flags)} flags ({summary}){llm_note} → {output}")
        if args.key:
            print(evaluate(turns, transcript_flags, args.key))
    return 0


if __name__ == "__main__":
    sys.exit(main())
