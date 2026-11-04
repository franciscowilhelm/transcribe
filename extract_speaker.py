#!/usr/bin/env python3
"""Extract every turn of one speaker from transcript Word documents.

Reads the .docx files written by ``transcript_to_docx.py``: a "Transcript
Speaker" paragraph names the speaker, and the "Transcript Text" paragraphs
after it are that speaker's turns, each optionally opening with a timestamp.
Turns shorter than ``--min-words`` (default 3) are skipped, which drops
backchannels such as "Mhm." or "Ja, genau."

Writes a tab-separated table (file, time, text) to stdout or ``--output``,
one row per turn, ready for a spreadsheet or pandas.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from docx import Document

from console import force_utf8
from transcript_to_docx import SPEAKER_STYLE, TEXT_STYLE


# The timestamp run written by transcript_to_docx.py: "01:55" or "1:02:03" plus two em spaces
TIMESTAMP_PATTERN = re.compile(r"^(?P<time>(?:\d+:)?\d{1,2}:\d{2}) +")
WORD_PATTERN = re.compile(r"\w+(?:[-'’]\w+)*")


@dataclass
class Part:
    file: str
    time: str
    text: str


def count_words(text: str) -> int:
    return len(WORD_PATTERN.findall(text))


def extract_parts(path: Path, speaker: str, min_words: int) -> list[Part]:
    parts = []
    current = None
    for paragraph in Document(path).paragraphs:
        style = paragraph.style.name if paragraph.style is not None else ""
        if style == SPEAKER_STYLE:
            current = paragraph.text.strip()
        elif style == TEXT_STYLE and current is not None and current.casefold() == speaker.casefold():
            text = paragraph.text.strip()
            match = TIMESTAMP_PATTERN.match(text)
            time = match["time"] if match else ""
            text = text[match.end():].strip() if match else text
            if count_words(text) >= min_words:
                parts.append(Part(path.name, time, text))
    return parts


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract one speaker's turns from transcript_to_docx.py .docx files."
    )
    parser.add_argument("inputs", type=Path, nargs="+", help="Transcript Word documents (.docx)")
    parser.add_argument(
        "-s", "--speaker", default="Interviewerin",
        help="Speaker name as shown in the document (default: Interviewerin; case-insensitive)",
    )
    parser.add_argument(
        "--min-words", type=int, default=3,
        help="Skip turns with fewer words than this (default: 3)",
    )
    parser.add_argument("-o", "--output", type=Path, help="Output .tsv path (default: stdout)")
    force_utf8()  # before argparse, which prints help and errors
    args = parser.parse_args()

    parts = []
    for path in args.inputs:
        try:
            found = extract_parts(path, args.speaker, args.min_words)
        except Exception as error:  # python-docx raises several types for unreadable files
            parser.error(f"{path}: {error}")
        if not found:
            print(f"⚠ no turns by {args.speaker!r} in {path}", file=sys.stderr)
        parts.extend(found)

    with (args.output.open("w", encoding="utf-8", newline="") if args.output else sys.stdout) as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["file", "time", "text"])
        writer.writerows([part.file, part.time, part.text] for part in parts)
    if args.output:
        print(f"✓ {len(parts)} turns by {args.speaker} → {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
