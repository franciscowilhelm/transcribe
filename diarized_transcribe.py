#!/usr/bin/env python3
"""Two-speaker German and Swiss German transcription with diarization."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from pywhispercpp.model import Model
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from hf_transcribe import SAMPLE_RATE, decode_audio, select_device


DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"
GRANITE_MODEL = "ibm-granite/granite-speech-4.1-2b-plus"
FLIX_MODEL = "Flix-AI/flix-swissgerman-full"
HF_CHUNK_SECONDS = 30.0
GRANITE_CHUNK_SECONDS = 240.0
GRANITE_TIMESTAMP_PROMPT = (
    "Timestamps: Transcribe the speech. After each word, add a timestamp tag "
    "showing the end time in centiseconds, e.g. hello [T:45] world [T:82]"
)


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


def format_timestamp(seconds: float, decimal: str = ",") -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{decimal}{millis:03d}"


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
) -> list[Word]:
    """Assign each ASR word to the best overlapping exclusive speaker interval."""
    speaker_names = speaker_names or {}
    for word in words:
        overlaps = [(interval_overlap(word.start, word.end, turn), turn) for turn in exclusive]
        positive = [(amount, turn) for amount, turn in overlaps if amount > 0]
        if positive:
            _, selected = max(positive, key=lambda item: (item[0], -item[1].start))
            word.speaker = selected.speaker
        elif exclusive:
            midpoint = (word.start + word.end) / 2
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
                if interval_overlap(word.start, word.end, turn) > 0
            }
        )
        word.overlap = len(active) > 1
        word.alternate_speakers = [speaker for speaker in active if speaker != word.speaker]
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


def cpp_words(input_path: Path, model_name: str, device: str) -> list[Word]:
    if device == "metal":
        os.environ["GGML_METAL"] = "1"
    elif device == "cuda":
        os.environ["GGML_CUDA"] = "1"
    model = Model(model_name, n_threads=8)
    segments = model.transcribe(
        str(input_path),
        language="de",
        n_threads=6,
        no_context=True,
        n_max_text_ctx=64,
        temperature_inc=0.2,
        no_speech_thold=0.6,
        logprob_thold=-1.0,
        entropy_thold=2.4,
        token_timestamps=True,
        split_on_word=True,
        max_len=1,
        extract_probability=True,
    )
    words: list[Word] = []
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        probability = float(segment.probability)
        words.append(
            Word(
                id=len(words),
                text=text,
                start=segment.t0 / 100.0,
                end=segment.t1 / 100.0,
                confidence=probability if math.isfinite(probability) else None,
            )
        )
    return words


def hf_tokens_to_words(
    tokenizer: Any,
    token_ids: list[int],
    timestamps: list[float],
    chunk_offset: float,
    chunk_end: float,
) -> list[Word]:
    """Group timestamped Whisper BPE tokens into timestamped words."""
    special_ids = set(tokenizer.all_special_ids)
    pieces: list[tuple[str, float]] = []
    for token_id, timestamp in zip(token_ids, timestamps):
        if token_id in special_ids or not math.isfinite(timestamp):
            continue
        piece = tokenizer.decode(
            [token_id], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        if piece:
            pieces.append((piece, chunk_offset + float(timestamp)))

    grouped: list[tuple[str, float, float]] = []
    current_text = ""
    current_start = chunk_offset
    for piece, start in pieces:
        if piece[:1].isspace() and current_text.strip():
            grouped.append((current_text.strip(), current_start, start))
            current_text = ""
        if not current_text:
            current_start = start
        current_text += piece
    if current_text.strip():
        grouped.append((current_text.strip(), current_start, chunk_end))
    return [
        Word(index, text, start, max(start, end))
        for index, (text, start, end) in enumerate(grouped)
    ]


def hf_words(input_path: Path, model_id: str, device: str) -> tuple[list[Word], list[str]]:
    """Transcribe a Whisper checkpoint with word timestamps."""
    hf_device = "mps" if device == "metal" else device
    hf_device, dtype = select_device(hf_device)
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id,
        dtype=dtype,
        low_cpu_mem_usage=True,
        use_safetensors=True,
    ).to(hf_device)
    model.eval()
    audio = decode_audio(input_path)
    chunk_size = int(HF_CHUNK_SECONDS * SAMPLE_RATE)
    words: list[Word] = []
    warnings: list[str] = []

    for chunk_index, start in enumerate(range(0, len(audio), chunk_size), start=1):
        chunk = audio[start : start + chunk_size]
        offset = start / SAMPLE_RATE
        end = (start + len(chunk)) / SAMPLE_RATE
        inputs = processor(
            chunk,
            sampling_rate=SAMPLE_RATE,
            return_attention_mask=True,
            return_tensors="pt",
        )
        print(f"Transcribing ASR chunk {chunk_index}...", flush=True)
        with torch.inference_mode():
            generated = model.generate(
                inputs.input_features.to(device=hf_device, dtype=dtype),
                attention_mask=inputs.attention_mask.to(hf_device),
                language="de",
                task="transcribe",
                condition_on_prev_tokens=False,
                return_token_timestamps=True,
                return_dict_in_generate=True,
                num_beams=1,
            )
        chunk_words = hf_tokens_to_words(
            processor.tokenizer,
            generated["sequences"][0].detach().cpu().tolist(),
            generated["token_timestamps"][0].detach().cpu().tolist(),
            offset,
            end,
        )
        for word in chunk_words:
            word.id = len(words)
            words.append(word)
    return words, warnings


def granite_timestamped_words(
    text: str, chunk_offset: float, chunk_end: float
) -> list[Word]:
    """Parse Granite Plus ``word [T:centiseconds]`` timestamp output."""
    words: list[Word] = []
    previous_end = chunk_offset
    for raw_text, centiseconds in re.findall(r"(.*?)\s*\[T:(\d+)\]", text):
        end = min(chunk_end, chunk_offset + int(centiseconds) / 100.0)
        end = max(previous_end, end)
        word_text = raw_text.strip()
        if word_text and word_text != "_":
            words.append(Word(len(words), word_text, previous_end, end))
        previous_end = end
    return words


def patch_mlx_audio_granite_plus_encoder() -> None:
    """Add the intermediate-layer concatenation missing in mlx-audio 0.4.7.

    Granite Speech Plus declares a 2048-wide projector input made from encoder
    layer 3 concatenated with the final 1024-wide state. mlx-audio currently
    ignores ``cat_hidden_layers`` and otherwise fails with an addmm shape error.
    """
    import mlx.core as mx
    from mlx_audio.stt.models.granite_speech.granite_speech import CTCEncoder

    if getattr(CTCEncoder, "_granite_plus_compat", False):
        return
    original_call = CTCEncoder.__call__

    def call_with_concatenated_layer(self: Any, x: Any) -> Any:
        target_width = getattr(self, "_projector_encoder_hidden_size", None)
        if target_width != self.config.hidden_dim * 2:
            return original_call(self, x)
        x = self.input_linear(x)
        exported = None
        for index, layer in enumerate(self.layers, start=1):
            x = layer(x, attention_dists=self._attention_dists)
            if index == 3:
                exported = x
            if index == self.num_layers // 2:
                x_mid = self.out(x)
                x = x + self.out_mid(mx.softmax(x_mid, axis=-1))
        return mx.concatenate([exported, x], axis=-1)

    CTCEncoder.__call__ = call_with_concatenated_layer
    CTCEncoder._granite_plus_compat = True


def granite_words(input_path: Path, model_id: str, device: str) -> tuple[list[Word], list[str]]:
    """Transcribe with Granite Speech Plus through MLX on Apple Silicon."""
    if device != "metal":
        raise RuntimeError(
            "The mlx-audio Granite backend requires Apple Silicon/Metal; "
            "choose --backend cpp on other systems."
        )
    try:
        from mlx_audio.stt import load
    except ImportError as error:
        raise RuntimeError("mlx-audio is not installed; run `uv sync`") from error

    patch_mlx_audio_granite_plus_encoder()
    model = load(model_id)
    model.encoder._projector_encoder_hidden_size = (
        model.config.projector_config.encoder_hidden_size
    )
    audio = decode_audio(input_path)
    chunk_size = int(GRANITE_CHUNK_SECONDS * SAMPLE_RATE)
    words: list[Word] = []
    warnings: list[str] = []
    for chunk_index, start in enumerate(range(0, len(audio), chunk_size), start=1):
        chunk = audio[start : start + chunk_size]
        offset = start / SAMPLE_RATE
        end = (start + len(chunk)) / SAMPLE_RATE
        print(f"Transcribing Granite ASR chunk {chunk_index}...", flush=True)
        result = model.generate(
            chunk,
            prompt=GRANITE_TIMESTAMP_PROMPT,
            max_tokens=4096,
            temperature=0.0,
            repetition_penalty=1.05,
        )
        chunk_words = granite_timestamped_words(result.text, offset, end)
        if not chunk_words:
            warnings.append(
                f"Granite ASR chunk {chunk_index} returned no parseable word timestamps"
            )
        for word in chunk_words:
            word.id = len(words)
            words.append(word)
    return words, warnings


def choose_asr_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if sys.platform == "darwin" and torch.backends.mps.is_available():
        return "metal"
    return "cpu"


def choose_diarization_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if sys.platform == "darwin" and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def run_diarization(
    audio: np.ndarray,
    num_speakers: int,
    device: str,
) -> tuple[list[Interval], list[Interval]]:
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


def write_outputs(
    input_path: Path,
    output_dir: Path,
    metadata: dict[str, Any],
    words: list[Word],
    turns: list[Turn],
    exclusive: list[Interval],
    regular: list[Interval],
    warnings: list[str],
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    base = output_dir / f"{input_path.stem}_diarized"
    paths = {
        "json": base.with_suffix(".json"),
        "txt": base.with_suffix(".txt"),
        "srt": base.with_suffix(".srt"),
    }
    payload = {
        "metadata": metadata,
        "diagnostics": {
            "unassigned_word_count": sum(word.speaker == "UNKNOWN" for word in words),
            "overlapping_word_count": sum(word.overlap for word in words),
            "warnings": warnings,
        },
        "speakers": sorted({word.speaker for word in words}),
        "words": [asdict(word) for word in words],
        "turns": [asdict(turn) for turn in turns],
        "diarization": {
            "exclusive": [asdict(interval) for interval in exclusive],
            "regular": [asdict(interval) for interval in regular],
        },
    }
    paths["json"].write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    paths["txt"].write_text(render_txt(turns), encoding="utf-8")
    paths["srt"].write_text(render_srt(turns, words), encoding="utf-8")
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Transcribe two-speaker German or Swiss German audio with speaker labels."
    )
    parser.add_argument("input_file")
    parser.add_argument("--language", required=True, choices=["de", "gsw"])
    parser.add_argument(
        "--backend", default="auto", choices=["auto", "cpp", "hf", "granite"]
    )
    parser.add_argument("--num-speakers", type=int, default=2)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "metal", "cuda"])
    parser.add_argument(
        "--diarization-device",
        default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
    )
    parser.add_argument("--speaker-name", action="append", default=[], metavar="SPEAKER_00=NAME")
    parser.add_argument("--output-dir", type=Path, default=Path("transcriptions"))
    parser.add_argument("--model", help="Override the ASR model ID/name")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    input_path = Path(args.input_file)
    if not input_path.is_file():
        parser.error(f"input file not found: {input_path}")
    if args.num_speakers < 1:
        parser.error("--num-speakers must be at least 1")
    try:
        speaker_names = parse_speaker_names(args.speaker_name)
    except ValueError as error:
        parser.error(str(error))

    backend = args.backend
    if backend == "auto":
        backend = "hf" if args.language == "gsw" else "cpp"
    if args.model:
        model_name = args.model
    elif backend == "hf":
        model_name = FLIX_MODEL
    elif backend == "granite":
        model_name = GRANITE_MODEL
    else:
        model_name = "large-v3"
    asr_device = choose_asr_device(args.device)
    diarization_device = choose_diarization_device(args.diarization_device)
    started = time.perf_counter()
    warnings: list[str] = []

    print(f"Decoding {input_path}...")
    try:
        audio = decode_audio(input_path)
        duration = len(audio) / SAMPLE_RATE
        print(f"Diarizing with {DIARIZATION_MODEL} on {diarization_device}...")
        exclusive, regular = run_diarization(
            audio, args.num_speakers, diarization_device
        )
        exclusive, regular, _ = canonicalize_speakers(exclusive, regular)
        print(f"Transcribing with {backend}:{model_name} on {asr_device}...")
        if backend == "cpp":
            words = cpp_words(input_path, model_name, asr_device)
        elif backend == "hf":
            words, asr_warnings = hf_words(input_path, model_name, asr_device)
            warnings.extend(asr_warnings)
        elif backend == "granite":
            words, asr_warnings = granite_words(input_path, model_name, asr_device)
            warnings.extend(asr_warnings)
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    assign_speakers(words, exclusive, regular, speaker_names)
    turns = merge_turns(words)
    unassigned = sum(word.speaker == "UNKNOWN" for word in words)
    if unassigned:
        warnings.append(f"{unassigned} words could not be assigned to a speaker")
    elapsed = time.perf_counter() - started
    metadata = {
        "input_file": input_path.name,
        "duration_seconds": duration,
        "language": args.language,
        "asr_backend": backend,
        "asr_model": model_name,
        "diarization_model": DIARIZATION_MODEL,
        "num_speakers": args.num_speakers,
        "asr_device": asr_device,
        "diarization_device": diarization_device,
        "speaker_names": speaker_names,
        "elapsed_seconds": elapsed,
    }
    paths = write_outputs(
        input_path,
        args.output_dir,
        metadata,
        words,
        turns,
        exclusive,
        regular,
        warnings,
    )
    print(f"Completed in {elapsed:.1f}s: {len(words)} words, {len(turns)} turns")
    for kind, path in paths.items():
        print(f"{kind.upper()}: {path}")
    for warning in warnings:
        print(f"Warning: {warning}")


if __name__ == "__main__":
    main()
