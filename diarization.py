"""Speaker diarization for transcribe.py ``--speakers``.

A diarizer finds who spoke when: NVIDIA Nemotron 3 Diarization through MLX on
Apple Silicon or through Transformers on CUDA/XPU/CPU (Linux and Windows-NVIDIA),
pyannote Community-1 elsewhere (``--diarizer`` picks either). Each ASR word is then
assigned to the speaker whose turn it overlaps most, and consecutive words are
merged into speaker turns for the txt/srt/vtt/json renderers.
"""

from __future__ import annotations

import json
import math
import os
import platform
import re
import sys
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

import numpy as np
import torch

from capabilities import has_nemotron3_diarization, mlx_audio_available
from hf_transcribe import SAMPLE_RATE, warn_if_cuda_torch_missing, xpu_available


DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"
# The canonical checkpoint: Transformers wherever the release supports it, MLX
# on the Mac.
NEMOTRON_MODEL = "nvidia/Nemotron-3-Diarization"
NEMOTRON_MLX_MODEL = "mlx-community/Nemotron-3-Diarization"
NEMOTRON_MAX_SPEAKERS = 8
# --diarizer name -> model
DIARIZERS = {"pyannote": DIARIZATION_MODEL, "nemotron": NEMOTRON_MODEL}
# Nemotron placed speakers better than pyannote in a blind listening test on three
# interviews (2026-11-23; see README, "Comparing speaker setups").
APPLE_SILICON = sys.platform == "darwin" and platform.machine() == "arm64"
# Follow what is installed, not the operating system: MLX on Apple Silicon, or
# any transformers release that carries nemotron3_diarization.
_NEMOTRON_AVAILABLE = (APPLE_SILICON and mlx_audio_available()) or has_nemotron3_diarization()
DEFAULT_DIARIZER = "nemotron" if _NEMOTRON_AVAILABLE else "pyannote"


def nemotron_available() -> bool:
    """Whether MLX or transformers can run Nemotron in this environment."""
    return _NEMOTRON_AVAILABLE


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
    """Pick the best available device for diarization.

    Nemotron can use CUDA, XPU or MPS; pyannote still maps XPU to CPU below.
    """
    if requested in {"auto", "xpu", "cuda"}:
        warn_if_cuda_torch_missing()
    if requested == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if xpu_available():
            return "xpu"
        if sys.platform == "darwin" and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if requested == "xpu":
        return "xpu" if xpu_available() else "cpu"
    return "mps" if requested == "metal" else requested


def run_diarization(
    audio: np.ndarray,
    num_speakers: int | None,
    device: str,
    diarizer: str = DEFAULT_DIARIZER,
) -> tuple[list[Interval], list[Interval]]:
    """Return ``(exclusive, regular)`` speaker intervals with canonical labels.

    ``regular`` may hold overlapping speech; ``exclusive`` has one speaker at a
    time. ``num_speakers=None`` lets the diarizer estimate the speaker count.
    """
    if diarizer == "nemotron":
        exclusive, regular = run_nemotron(audio, num_speakers, device)
    elif diarizer == "pyannote":
        exclusive, regular = run_pyannote(audio, num_speakers, device)
    else:
        raise ValueError(f"unknown diarizer {diarizer!r}; choose from {sorted(DIARIZERS)}")
    exclusive, regular, _ = canonicalize_speakers(exclusive, regular)
    return exclusive, regular


def constant_runs(values: np.ndarray) -> list[tuple[int, int, Any]]:
    """``(start, end, value)`` for each stretch of equal values in a 1-D array."""
    if not len(values):
        return []
    edges = np.flatnonzero(values[1:] != values[:-1]) + 1
    starts = [0, *edges.tolist()]
    ends = [*edges.tolist(), len(values)]
    return [(start, end, values[start].item()) for start, end in zip(starts, ends)]


def probability_intervals(
    probabilities: np.ndarray,
    frame_seconds: float,
    num_speakers: int | None = None,
    threshold: float = 0.5,
) -> tuple[list[Interval], list[Interval]]:
    """Turn frame-level speaker probabilities into ``(exclusive, regular)`` intervals.

    ``probabilities`` has one row per frame and one column per speaker slot. A
    speaker is active in a frame above ``threshold``; several can be active at
    once, which gives the regular intervals. The exclusive intervals give each
    frame to the most probable active speaker. With ``num_speakers``, only the
    slots active for the longest are kept.
    """
    active = probabilities > threshold
    if num_speakers is not None and num_speakers < active.shape[1]:
        ranked = sorted(
            range(active.shape[1]),
            key=lambda slot: (-int(active[:, slot].sum()), -float(probabilities[:, slot].sum())),
        )
        active[:, ranked[num_speakers:]] = False

    def interval(start: int, end: int, slot: int) -> Interval:
        return Interval(start * frame_seconds, end * frame_seconds, f"SLOT_{slot}")

    regular = [
        interval(start, end, slot)
        for slot in range(active.shape[1])
        for start, end, on in constant_runs(active[:, slot])
        if on
    ]
    winner = np.where(active.any(axis=1), np.where(active, probabilities, -1.0).argmax(axis=1), -1)
    exclusive = [
        interval(start, end, slot) for start, end, slot in constant_runs(winner) if slot >= 0
    ]
    return exclusive, regular


def run_nemotron(
    audio: np.ndarray, num_speakers: int | None, device: str = "cpu"
) -> tuple[list[Interval], list[Interval]]:
    """Diarize with NVIDIA Nemotron 3 Diarization.

    Apple Silicon prefers MLX; everywhere Transformers can be used instead, on
    ``device`` (CUDA, XPU, MPS or CPU).
    """
    if num_speakers is not None and num_speakers > NEMOTRON_MAX_SPEAKERS:
        raise RuntimeError(f"Nemotron handles at most {NEMOTRON_MAX_SPEAKERS} speakers")
    if APPLE_SILICON and mlx_audio_available():
        return run_nemotron_mlx(audio, num_speakers)
    return run_nemotron_transformers(audio, num_speakers, device)


def run_nemotron_mlx(
    audio: np.ndarray, num_speakers: int | None
) -> tuple[list[Interval], list[Interval]]:
    """Diarize with Nemotron 3 Diarization through MLX (Apple Silicon)."""
    try:
        import mlx.core as mx
        from mlx_audio.vad import load
    except ImportError as error:  # also raised when no Metal device is reachable
        raise RuntimeError(f"Could not load MLX for the nemotron diarizer: {error}") from error

    print(f"Diarizing with {NEMOTRON_MLX_MODEL} on MLX...", flush=True)
    model = load(NEMOTRON_MLX_MODEL, strict=True)
    result = model.generate(audio, sample_rate=SAMPLE_RATE)
    probabilities = np.array(result.speaker_probs.astype(mx.float32))
    processor = model.config.processor_config
    frame_seconds = (
        processor.hop_length * model.config.output_subsampling_factor / processor.sampling_rate
    )
    return probability_intervals(probabilities, frame_seconds, num_speakers)


def run_nemotron_transformers(
    audio: np.ndarray, num_speakers: int | None, device: str
) -> tuple[list[Interval], list[Interval]]:
    """Diarize with Nemotron 3 Diarization through Transformers (CUDA/XPU/CPU)."""
    try:
        from transformers import AutoModelForAudioFrameClassification, AutoProcessor
    except ImportError as error:
        raise RuntimeError(
            "transformers is not installed; run `uv sync`"
        ) from error

    print(f"Diarizing with {NEMOTRON_MODEL} on {device}...", flush=True)
    processor = AutoProcessor.from_pretrained(NEMOTRON_MODEL)
    model = AutoModelForAudioFrameClassification.from_pretrained(
        NEMOTRON_MODEL, low_cpu_mem_usage=True
    )
    model = model.to(device)
    # Xe-LPG (XPU) has no bf16 and CPU has no fast bf16, so widen there; CUDA's own
    # bf16 is the checkpoint's precision (see select_device in hf_transcribe).
    if device in {"cpu", "xpu"} and model.dtype != torch.float32:
        model = model.to(torch.float32)
    model.eval()

    sampling_rate = processor.feature_extractor.sampling_rate
    inputs = processor(audio, sampling_rate=sampling_rate, return_tensors="pt")
    inputs = inputs.to(model.device, dtype=model.dtype)
    with torch.inference_mode():
        logits = model(**inputs).logits
    probabilities = logits.sigmoid().float()[0].cpu().numpy()
    frame_seconds = (
        processor.feature_extractor.hop_length / sampling_rate
    )
    return probability_intervals(probabilities, frame_seconds, num_speakers)


def run_pyannote(
    audio: np.ndarray, num_speakers: int | None, device: str
) -> tuple[list[Interval], list[Interval]]:
    """Diarize with pyannote Community-1."""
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
    if device == "xpu":
        print(
            "Note: pyannote diarization runs on CPU with an Intel GPU; "
            "use --diarizer nemotron for the GPU.",
            flush=True,
        )
        device = "cpu"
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
