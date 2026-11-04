"""Speaker diarization for transcribe.py ``--speakers``.

pyannote Community-1 finds who spoke when; each ASR word is then assigned to
the speaker whose turn it overlaps most, and consecutive words are merged into
speaker turns for the txt/srt/vtt/json renderers.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

import numpy as np
import torch

from hf_transcribe import SAMPLE_RATE, warn_if_cuda_torch_missing


DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"


@dataclass
class Interval:
    start: float
    end: float
    speaker: str


@dataclass
class Word:
    id: int
    text: str
    start: float
    end: float
    speaker: str = "UNKNOWN"
    speaker_name: str | None = None
    overlap: bool = False
    alternate_speakers: list[str] = field(default_factory=list)
    confidence: float | None = None
    inferred_speaker: bool = False  # labelled from a neighbouring word, not diarization


@dataclass
class Turn:
    id: int
    start: float
    end: float
    speaker: str
    speaker_name: str | None
    text: str
    word_ids: list[int]
    overlap: bool


def annotation_intervals(annotation: Any) -> list[Interval]:
    """Convert pyannote 3.x or 4.x annotations to a small stable structure."""
    if annotation is None:
        return []
    intervals: list[Interval] = []
    if hasattr(annotation, "itertracks"):
        for segment, _, speaker in annotation.itertracks(yield_label=True):
            intervals.append(Interval(float(segment.start), float(segment.end), str(speaker)))
    else:
        for item in annotation:
            if len(item) == 2:
                segment, speaker = item
            else:
                segment, _, speaker = item
            intervals.append(Interval(float(segment.start), float(segment.end), str(speaker)))
    return sorted(intervals, key=lambda value: (value.start, value.end, value.speaker))


def canonicalize_speakers(
    exclusive: list[Interval], regular: list[Interval]
) -> tuple[list[Interval], list[Interval], dict[str, str]]:
    """Rename arbitrary diarizer labels by their first chronological appearance."""
    first_seen: dict[str, float] = {}
    for interval in [*exclusive, *regular]:
        first_seen[interval.speaker] = min(
            first_seen.get(interval.speaker, math.inf), interval.start
        )
    mapping = {
        speaker: f"SPEAKER_{index:02d}"
        for index, (speaker, _) in enumerate(
            sorted(first_seen.items(), key=lambda item: (item[1], item[0]))
        )
    }

    def renamed(values: list[Interval]) -> list[Interval]:
        return [Interval(item.start, item.end, mapping[item.speaker]) for item in values]

    return renamed(exclusive), renamed(regular), mapping


def interval_overlap(start: float, end: float, interval: Interval) -> float:
    return max(0.0, min(end, interval.end) - max(start, interval.start))


def assign_speakers(
    words: list[Word],
    exclusive: list[Interval],
    regular: list[Interval],
    speaker_names: dict[str, str] | None = None,
    nearest_tolerance: float = 0.25,
    max_word_seconds: float = 0.6,
) -> list[Word]:
    """Assign each ASR word to the best overlapping exclusive speaker interval.

    Only the first ``max_word_seconds`` of a word count. Aligned words carry
    only a start time and end where the next word starts, so the last word
    before a reply would otherwise span the pause and be won by the other
    speaker. Zero-length words still get a 1 ms span so containment counts.

    Fallbacks, in order: the word's full span, the nearest turn within
    ``nearest_tolerance``, then the nearest already-labelled word. The last one
    mostly catches the first word of a 30 s chunk, which alignment pins to the
    chunk start even when speech begins later.
    """
    speaker_names = speaker_names or {}
    for word in words:
        span_end = max(min(word.end, word.start + max_word_seconds), word.start + 0.001)
        overlaps = [(interval_overlap(word.start, span_end, turn), turn) for turn in exclusive]
        positive = [(amount, turn) for amount, turn in overlaps if amount > 0]
        if not positive:
            overlaps = [(interval_overlap(word.start, word.end, turn), turn) for turn in exclusive]
            positive = [(amount, turn) for amount, turn in overlaps if amount > 0]
        if positive:
            _, selected = max(positive, key=lambda item: (item[0], -item[1].start))
            word.speaker = selected.speaker
        elif exclusive:
            midpoint = (word.start + span_end) / 2
            distance, selected = min(
                (
                    (
                        min(abs(midpoint - turn.start), abs(midpoint - turn.end)),
                        turn,
                    )
                    for turn in exclusive
                ),
                key=lambda item: (item[0], item[1].start, item[1].speaker),
            )
            if distance <= nearest_tolerance:
                word.speaker = selected.speaker

        active = sorted(
            {
                turn.speaker
                for turn in regular
                if interval_overlap(word.start, span_end, turn) > 0
            }
        )
        word.overlap = len(active) > 1
        word.alternate_speakers = active

    labelled = [word for word in words if word.speaker != "UNKNOWN"]
    for word in words:
        if word.speaker == "UNKNOWN" and labelled:
            word.speaker = min(labelled, key=lambda other: abs(other.start - word.start)).speaker
            word.inferred_speaker = True
        word.alternate_speakers = [s for s in word.alternate_speakers if s != word.speaker]
        word.speaker_name = speaker_names.get(word.speaker)
    return words


def join_word_text(words: Iterable[Word]) -> str:
    text = " ".join(word.text.strip() for word in words if word.text.strip())
    return re.sub(r"\s+([,.;:!?])", r"\1", text).strip()


def merge_turns(words: list[Word], max_gap: float = 1.5) -> list[Turn]:
    turns: list[Turn] = []
    current: list[Word] = []
    for word in words:
        if current and (
            word.speaker != current[-1].speaker or word.start - current[-1].end > max_gap
        ):
            turns.append(_make_turn(len(turns), current))
            current = []
        current.append(word)
    if current:
        turns.append(_make_turn(len(turns), current))
    return turns


def _make_turn(turn_id: int, words: list[Word]) -> Turn:
    return Turn(
        id=turn_id,
        start=words[0].start,
        end=words[-1].end,
        speaker=words[0].speaker,
        speaker_name=words[0].speaker_name,
        text=join_word_text(words),
        word_ids=[word.id for word in words],
        overlap=any(word.overlap for word in words),
    )


def format_timestamp(seconds: float, decimal: str = ",") -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{decimal}{millis:03d}"


def words_from_tuples(words: Iterable[tuple[str, float, float]]) -> list[Word]:
    return [Word(index, text, start, end) for index, (text, start, end) in enumerate(words)]


def choose_diarization_device(requested: str) -> str:
    """Map a transcribe.py ``--device`` value to a device pyannote can use."""
    if requested in {"auto", "xpu", "cuda"}:
        warn_if_cuda_torch_missing()
    if requested in {"auto", "xpu"}:
        if torch.cuda.is_available():
            return "cuda"
        if sys.platform == "darwin" and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    return "mps" if requested == "metal" else requested


def run_diarization(
    audio: np.ndarray,
    num_speakers: int | None,
    device: str,
) -> tuple[list[Interval], list[Interval]]:
    """Return ``(exclusive, regular)`` speaker intervals with canonical labels.

    ``num_speakers=None`` lets pyannote estimate the speaker count.
    """
    with warnings.catch_warnings():
        # pyannote warns at import when torchcodec cannot load FFmpeg's shared
        # libraries (torchcodec 0.15 predates Homebrew's FFmpeg 9). We always
        # pass preloaded waveforms, which is the workaround the warning itself
        # recommends, so torchcodec is never used.
        warnings.filterwarnings("ignore", message=r"\s*torchcodec is not installed correctly")
        try:
            from pyannote.audio import Pipeline
            from pyannote.audio.telemetry import set_telemetry_metrics
        except ImportError as error:
            raise RuntimeError("pyannote.audio is not installed; run `uv sync`") from error

    set_telemetry_metrics(False)
    token = os.environ.get("HF_TOKEN")
    try:
        pipeline = Pipeline.from_pretrained(DIARIZATION_MODEL, token=token)
    except Exception as error:
        raise RuntimeError(
            "Could not load pyannote Community-1. Set HF_TOKEN to a read token and "
            "accept the model agreement at "
            "https://huggingface.co/pyannote/speaker-diarization-community-1"
        ) from error
    if device != "cpu":
        pipeline.to(torch.device(device))
    print(f"Diarizing with {DIARIZATION_MODEL} on {device}...", flush=True)
    waveform = torch.from_numpy(audio).unsqueeze(0)
    output = pipeline(
        {"waveform": waveform, "sample_rate": SAMPLE_RATE},
        num_speakers=num_speakers,
    )
    regular = annotation_intervals(output.speaker_diarization)
    exclusive = annotation_intervals(
        getattr(output, "exclusive_speaker_diarization", output.speaker_diarization)
    )
    exclusive, regular, _ = canonicalize_speakers(exclusive, regular)
    return exclusive, regular


def parse_speaker_names(values: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"speaker name must use SPEAKER_00=Name: {value}")
        speaker, name = value.split("=", 1)
        if not re.fullmatch(r"SPEAKER_\d{2}", speaker) or not name.strip():
            raise ValueError(f"invalid speaker mapping: {value}")
        result[speaker] = name.strip()
    return result


def turn_label(turn: Turn) -> str:
    return f"{turn.speaker} ({turn.speaker_name})" if turn.speaker_name else turn.speaker


def render_txt(turns: list[Turn]) -> str:
    return "\n\n".join(
        f"[{format_timestamp(turn.start, '.')} --> {format_timestamp(turn.end, '.')}] "
        f"{turn_label(turn)}: {turn.text}"
        for turn in turns
    )


def subtitle_cues(
    turn: Turn,
    words_by_id: dict[int, Word],
    max_duration: float = 7.0,
    max_characters: int = 84,
) -> list[tuple[float, float, str]]:
    cues: list[tuple[float, float, str]] = []
    current: list[Word] = []
    for word_id in turn.word_ids:
        word = words_by_id[word_id]
        proposed = [*current, word]
        duration = proposed[-1].end - proposed[0].start
        length = len(join_word_text(proposed)) + len(turn_label(turn)) + 2
        if current and (duration > max_duration or length > max_characters):
            cues.append((current[0].start, current[-1].end, join_word_text(current)))
            current = []
        current.append(word)
    if current:
        cues.append((current[0].start, current[-1].end, join_word_text(current)))
    return cues


def render_srt(turns: list[Turn], words: list[Word]) -> str:
    words_by_id = {word.id: word for word in words}
    blocks: list[str] = []
    cue_number = 1
    for turn in turns:
        for start, end, text in subtitle_cues(turn, words_by_id):
            blocks.append(
                f"{cue_number}\n{format_timestamp(start)} --> {format_timestamp(end)}\n"
                f"{turn_label(turn)}: {text}"
            )
            cue_number += 1
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def render_vtt(turns: list[Turn], words: list[Word]) -> str:
    words_by_id = {word.id: word for word in words}
    blocks = ["WEBVTT"]
    for turn in turns:
        for start, end, text in subtitle_cues(turn, words_by_id):
            blocks.append(
                f"{format_timestamp(start, '.')} --> {format_timestamp(end, '.')}\n"
                f"<v {turn_label(turn)}>{text}"
            )
    return "\n\n".join(blocks) + "\n"


def render_json(
    metadata: dict[str, Any],
    words: list[Word],
    turns: list[Turn],
    exclusive: list[Interval],
    regular: list[Interval],
) -> str:
    payload = {
        "metadata": metadata,
        "diagnostics": {
            "unassigned_word_count": sum(word.speaker == "UNKNOWN" for word in words),
            "inferred_speaker_word_count": sum(word.inferred_speaker for word in words),
            "overlapping_word_count": sum(word.overlap for word in words),
        },
        "speakers": sorted({word.speaker for word in words}),
        "words": [asdict(word) for word in words],
        "turns": [asdict(turn) for turn in turns],
        "diarization": {
            "exclusive": [asdict(interval) for interval in exclusive],
            "regular": [asdict(interval) for interval in regular],
        },
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)
