#!/usr/bin/env python3
"""Convert a speaker-labelled transcript (.txt) into a formatted Word document.

Reads the ``transcribe.py --speakers`` text output::

    [00:01:06.552 --> 00:01:14.701] SPEAKER_00: Okay, gerne. ...
    [00:01:17.067 --> 00:01:34.175] SPEAKER_01 (Anna): Also ich bin ...

Each speaker change starts with the speaker's name; consecutive turns by the
same speaker become separate paragraphs under one name. Every paragraph opens
with its start time in small grey type, set in the "Transcript Timestamp"
character style. Once the transcript has been checked against the audio, the
timestamps can be dropped by rerunning with ``--no-timestamps``, or hidden in
Word by switching that style to Hidden (Format > Font > Hidden).
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.shared import Pt, RGBColor


TURN_PATTERN = re.compile(
    r"^\[(?P<start>\d+:\d{2}:\d{2}(?:[.,]\d+)?) --> (?P<end>\d+:\d{2}:\d{2}(?:[.,]\d+)?)\] "
    r"(?P<speaker>\S+)(?: \((?P<name>[^)]*)\))?: ?(?P<text>.*)$"
)

TIMESTAMP_STYLE = "Transcript Timestamp"
SPEAKER_STYLE = "Transcript Speaker"
TEXT_STYLE = "Transcript Text"
TIMESTAMP_COLOR = RGBColor(0x9A, 0x9A, 0x9A)
# Muted, print-safe colours that tell speakers apart without shouting.
SPEAKER_COLORS = [
    RGBColor(0x1F, 0x4E, 0x79),
    RGBColor(0x8A, 0x3B, 0x12),
    RGBColor(0x2E, 0x6B, 0x3A),
    RGBColor(0x6A, 0x3D, 0x7C),
    RGBColor(0x7A, 0x6A, 0x12),
    RGBColor(0x2F, 0x6F, 0x73),
]


@dataclass
class Turn:
    start: float
    end: float
    speaker: str
    name: str | None
    text: str


def parse_seconds(timestamp: str) -> float:
    hours, minutes, seconds = timestamp.replace(",", ".").split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def parse_transcript(text: str) -> list[Turn]:
    """Parse turns; a line without a timestamp header continues the previous turn."""
    turns: list[Turn] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        match = TURN_PATTERN.match(line)
        if match:
            turns.append(
                Turn(
                    parse_seconds(match["start"]),
                    parse_seconds(match["end"]),
                    match["speaker"],
                    (match["name"] or "").strip() or None,
                    match["text"].strip(),
                )
            )
        elif turns:
            turns[-1].text = f"{turns[-1].text} {line}".strip()
        else:
            raise ValueError(
                f"line {line_number} is not a speaker turn; expected "
                "'[HH:MM:SS.mmm --> HH:MM:SS.mmm] SPEAKER_00: text' "
                "(transcribe.py --speakers output)"
            )
    return turns


def format_clock(seconds: float, with_hours: bool) -> str:
    hours, remainder = divmod(int(seconds), 3600)
    minutes, secs = divmod(remainder, 60)
    if with_hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def parse_speaker_names(values: list[str]) -> dict[str, str]:
    names: dict[str, str] = {}
    for value in values:
        speaker, separator, name = value.partition("=")
        if not separator or not speaker.strip() or not name.strip():
            raise ValueError(f"speaker name must look like SPEAKER_00=Name: {value}")
        names[speaker.strip()] = name.strip()
    return names


def add_styles(document) -> None:
    styles = document.styles

    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)

    speaker = styles.add_style(SPEAKER_STYLE, WD_STYLE_TYPE.PARAGRAPH)
    speaker.base_style = normal
    speaker.font.bold = True
    speaker.paragraph_format.space_before = Pt(12)
    speaker.paragraph_format.space_after = Pt(2)
    speaker.paragraph_format.keep_with_next = True

    body = styles.add_style(TEXT_STYLE, WD_STYLE_TYPE.PARAGRAPH)
    body.base_style = normal
    body.paragraph_format.space_after = Pt(4)
    body.paragraph_format.line_spacing = 1.15

    timestamp = styles.add_style(TIMESTAMP_STYLE, WD_STYLE_TYPE.CHARACTER)
    timestamp.font.size = Pt(8)
    timestamp.font.color.rgb = TIMESTAMP_COLOR


def build_document(
    turns: list[Turn],
    title: str | None,
    speaker_names: dict[str, str],
    timestamps: bool,
):
    document = Document()
    add_styles(document)
    if title:
        document.add_heading(title, level=1)

    with_hours = any(turn.start >= 3600 for turn in turns)
    order = list(dict.fromkeys(turn.speaker for turn in turns))
    colors = {speaker: SPEAKER_COLORS[i % len(SPEAKER_COLORS)] for i, speaker in enumerate(order)}

    previous_speaker = None
    for turn in turns:
        if turn.speaker != previous_speaker:
            label = speaker_names.get(turn.speaker) or turn.name or turn.speaker
            run = document.add_paragraph(style=SPEAKER_STYLE).add_run(label)
            run.font.color.rgb = colors[turn.speaker]
            previous_speaker = turn.speaker
        paragraph = document.add_paragraph(style=TEXT_STYLE)
        if timestamps:
            # The gap is part of the timestamp run, so hiding the style leaves no indent
            paragraph.add_run(
                f"{format_clock(turn.start, with_hours)}\u2003\u2003", style=TIMESTAMP_STYLE
            )
        paragraph.add_run(turn.text)
    return document


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert a transcribe.py --speakers .txt transcript into a .docx document."
    )
    parser.add_argument("input", type=Path, help="Speaker-labelled transcript (.txt)")
    parser.add_argument(
        "-o", "--output", type=Path,
        help="Output .docx path (default: input path with .docx extension)",
    )
    parser.add_argument(
        "--speaker-name", action="append", default=[], metavar="SPEAKER_00=Name",
        help="Display name for a speaker label (repeatable); overrides names in the file",
    )
    parser.add_argument(
        "--title",
        help="Document heading (default: the input file name; pass '' for none)",
    )
    parser.add_argument(
        "--no-timestamps", action="store_true",
        help="Leave out timestamps, e.g. once the transcript has been verified",
    )
    args = parser.parse_args()

    try:
        speaker_names = parse_speaker_names(args.speaker_name)
        turns = parse_transcript(args.input.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not turns:
        parser.error(f"no speaker turns found in {args.input}")

    output = args.output or args.input.with_suffix(".docx")
    title = args.input.stem if args.title is None else args.title
    document = build_document(turns, title or None, speaker_names, not args.no_timestamps)
    document.save(output)
    speakers = len({turn.speaker for turn in turns})
    print(f"✓ {len(turns)} turns, {speakers} speakers → {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
