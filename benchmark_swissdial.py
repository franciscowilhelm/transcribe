#!/usr/bin/env python3
"""Benchmark Swiss German ASR checkpoints on the bundled SwissDial samples.

Word error rate against the manifest's Standard German references, after
lowercasing and stripping punctuation. Whisper checkpoints and Cohere
Transcribe go through a common ``transcribe(audio) -> str`` interface.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoProcessor

from hf_transcribe import decode_audio, load_speech_model, select_device, transcribe_chunks


# short name -> (engine, model ID)
MODELS = {
    "flurin": ("whisper", "Flurin17/whisper-large-v3-turbo-swiss-german"),
    "flix": ("whisper", "Flix-AI/flix-swissgerman-full"),
    "apex": ("whisper", "apexAI-Switzerland/whisper-large-v3-swissgerman"),
    "vanilla": ("whisper", "openai/whisper-large-v3"),
    "cohere": ("cohere", "Flurin17/cohere-transcribe-swiss-german"),
}
DEFAULT_MODELS = ["flurin", "flix", "cohere"]
SAMPLES_DIR = Path("tests/swiss-dial-samples")


class WhisperTranscriber:
    """Whisper checkpoints through the same path as ``transcribe.py``."""

    def __init__(self, model_id: str, device: str, dtype: torch.dtype):
        self.device = device
        self.dtype = dtype
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = load_speech_model(model_id, device, dtype)

    def transcribe(self, audio) -> str:
        return transcribe_chunks(
            audio, self.processor, self.model, self.device, self.dtype, 30.0
        )


def load_transcriber(engine: str, model_id: str, device: str, dtype: torch.dtype):
    if engine == "cohere":
        from cohere_engine import CohereTranscriber

        return CohereTranscriber(model_id, device, dtype)
    return WhisperTranscriber(model_id, device, dtype)


def load_samples(samples_dir: Path) -> list[dict[str, str]]:
    """Read clips and Standard German references from the SwissDial manifest.

    Rows without a Standard German reference are skipped.
    """
    with (samples_dir / "manifest.csv").open(encoding="utf-8", newline="") as handle:
        return [
            {
                "audio": str(samples_dir / row["audio_file"]),
                "dialect": row["dialect"].lower(),
                "reference": row["high_german"],
            }
            for row in csv.DictReader(handle)
            if row["high_german"].strip()
        ]


def normalized_words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    row = list(range(len(hypothesis) + 1))
    for ref_index, ref_word in enumerate(reference, start=1):
        next_row = [ref_index]
        for hyp_index, hyp_word in enumerate(hypothesis, start=1):
            next_row.append(
                min(
                    next_row[-1] + 1,
                    row[hyp_index] + 1,
                    row[hyp_index - 1] + (ref_word != hyp_word),
                )
            )
        row = next_row
    return row[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--models", nargs="+", choices=MODELS, default=DEFAULT_MODELS
    )
    parser.add_argument("--samples-dir", type=Path, default=SAMPLES_DIR)
    parser.add_argument(
        "--limit", type=int, help="Only the first N clips (quick smoke test)"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("benchmarks/swissdial.json")
    )
    args = parser.parse_args()

    device, dtype = select_device("auto")
    if device not in {"mps", "cuda"}:
        parser.error("This benchmark requires an MPS or CUDA GPU")
    clips = load_samples(args.samples_dir)[: args.limit]

    payload = {
        "dataset": f"SwissDial samples ({len(clips)} clips)",
        "normalization": "Unicode word tokens, lowercase, punctuation removed",
        "device": device,
        "dtype": str(dtype),
        "models": {},
    }
    for short_name in args.models:
        engine, model_id = MODELS[short_name]
        print(f"\nLoading {short_name}: {model_id} on {device}...", flush=True)
        started = time.perf_counter()
        transcriber = load_transcriber(engine, model_id, device, dtype)
        loaded = time.perf_counter()

        samples = []
        total_edits = 0
        total_reference_words = 0
        for clip in clips:
            print(f"{short_name}: {Path(clip['audio']).name}", flush=True)
            transcript = transcriber.transcribe(decode_audio(Path(clip["audio"])))
            reference_words = normalized_words(clip["reference"])
            edits = edit_distance(reference_words, normalized_words(transcript))
            total_edits += edits
            total_reference_words += len(reference_words)
            samples.append(
                {
                    **clip,
                    "hypothesis": transcript,
                    "edits": edits,
                    "reference_words": len(reference_words),
                    "wer": edits / len(reference_words),
                }
            )

        finished = time.perf_counter()
        payload["models"][short_name] = {
            "engine": engine,
            "model_id": model_id,
            "load_seconds": loaded - started,
            "transcribe_seconds": finished - loaded,
            "total_edits": total_edits,
            "total_reference_words": total_reference_words,
            "micro_wer": total_edits / total_reference_words,
            "samples": samples,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"{short_name} micro-WER: {100 * total_edits / total_reference_words:.1f}% "
            f"({finished - loaded:.1f} s for {len(clips)} clips)",
            flush=True,
        )
        del transcriber
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()

    print(f"\nResults: {args.output}")


if __name__ == "__main__":
    main()
