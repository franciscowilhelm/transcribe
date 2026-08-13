#!/usr/bin/env python3
"""Benchmark Whisper checkpoints on the 16 public SwissDial sample clips."""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from hf_transcribe import decode_audio, select_device, transcribe_chunks


MODELS = {
    "vanilla": "openai/whisper-large-v3",
    "flix": "Flix-AI/flix-swissgerman-full",
    "apex": "apexAI-Switzerland/whisper-large-v3-swissgerman",
}
DIALECTS = ("ag", "be", "bs", "gr", "lu", "sg", "ws", "zh")
REFERENCES = {
    "1682": (
        "Die Schweizer treffen im Final auf Russland, das die Slowakei im "
        "anderen Halbfinal mit drei zu zwei nach Penaltyschiessen niederrang."
    ),
    "2547": "Blair hatte sich unbemerkt in seinen Rücken geschlichen.",
}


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
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models", nargs="+", choices=MODELS, default=list(MODELS)
    )
    parser.add_argument(
        "--input-dir", type=Path, default=Path("input/swiss-dial-samples")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("benchmarks/swissdial-whisper.json")
    )
    args = parser.parse_args()

    device, dtype = select_device("auto")
    if device not in {"mps", "cuda"}:
        parser.error("This benchmark requires an MPS or CUDA GPU")

    payload = {
        "dataset": "SwissDial public samples",
        "references": REFERENCES,
        "normalization": "Unicode word tokens, lowercase, punctuation removed",
        "device": device,
        "models": {},
    }
    for short_name in args.models:
        model_id = MODELS[short_name]
        print(f"\nLoading {short_name}: {model_id} on {device}...", flush=True)
        started = time.perf_counter()
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id,
            dtype=dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        ).to(device)
        model.eval()

        samples = []
        total_edits = 0
        total_reference_words = 0
        for dialect in DIALECTS:
            for sentence_id in REFERENCES:
                input_path = args.input_dir / f"ch_{dialect}_{sentence_id}.wav"
                print(f"{short_name}: {input_path.name}", flush=True)
                transcript = transcribe_chunks(
                    decode_audio(input_path), processor, model, device, dtype, 30.0
                )
                reference_words = normalized_words(REFERENCES[sentence_id])
                hypothesis_words = normalized_words(transcript)
                edits = edit_distance(reference_words, hypothesis_words)
                total_edits += edits
                total_reference_words += len(reference_words)
                samples.append(
                    {
                        "dialect": "vs" if dialect == "ws" else dialect,
                        "file_dialect": dialect,
                        "sentence_id": sentence_id,
                        "reference": REFERENCES[sentence_id],
                        "hypothesis": transcript,
                        "edits": edits,
                        "reference_words": len(reference_words),
                        "wer": edits / len(reference_words),
                    }
                )

        payload["models"][short_name] = {
            "model_id": model_id,
            "elapsed_seconds": time.perf_counter() - started,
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
            f"{short_name} micro-WER: {100 * total_edits / total_reference_words:.1f}%",
            flush=True,
        )
        del model, processor
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()

    print(f"\nResults: {args.output}")


if __name__ == "__main__":
    main()
