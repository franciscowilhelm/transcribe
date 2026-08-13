#!/usr/bin/env python3
"""Transcribe audio with a Hugging Face Whisper checkpoint."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import xpu_runtime  # noqa: F401  - must precede torch; see its docstring
import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor


DEFAULT_MODEL = "Flurin17/whisper-large-v3-turbo-swiss-german"
SAMPLE_RATE = 16_000


def xpu_available() -> bool:
    """Report whether an Intel GPU is usable through torch's XPU backend."""
    return hasattr(torch, "xpu") and torch.xpu.is_available()


def select_device(
    requested: str, dtype: torch.dtype | None = None
) -> tuple[str, torch.dtype]:
    """Choose an available Transformers device and a suitable inference dtype.

    Pass ``dtype`` to override the per-device default.

    XPU defaults to fp32, unlike CUDA and MPS. Xe-LPG has no bf16 support and
    no XMX matrix units, so fp16 buys no matmul throughput there; measured, it
    was both slower than fp32 (7.07 vs 5.66 s per 30 s window) and the only
    configuration carrying a precision risk against the bf16 checkpoint. See
    mds/OPEN_POINTS.md sections B and D2.
    """
    requested = requested.lower()
    if requested == "auto":
        if torch.cuda.is_available():
            requested = "cuda"
        elif xpu_available():
            requested = "xpu"
        elif torch.backends.mps.is_available():
            requested = "mps"
        else:
            requested = "cpu"

    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested, but no CUDA device is available")
    if requested == "xpu" and not xpu_available():
        raise ValueError("XPU was requested, but no Intel GPU is available")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested, but Apple Metal acceleration is unavailable")
    if requested not in {"cpu", "cuda", "mps", "xpu"}:
        raise ValueError("device must be one of: auto, cpu, cuda, mps, xpu")

    if dtype is None:
        dtype = torch.float16 if requested in {"cuda", "mps"} else torch.float32
    return requested, dtype


def load_speech_model(model_id: str, device: str, dtype: torch.dtype):
    """Load a Whisper checkpoint onto ``device`` at ``dtype``.

    Any widening happens on the device, not on the CPU. Asking
    ``from_pretrained`` for fp32 directly materialises a full-width copy in
    CPU memory before the transfer, so both copies are live at once; for
    whisper-large-v3 that measured 12.48 GB of peak process memory against
    7.21 GB when staging in the checkpoint's own bf16 and casting afterwards.
    The result is identical either way — bf16 widens to fp32 exactly.

    ``device_map`` would be the idiomatic alternative but fails on this iGPU:
    it attempts a single 5.75 GiB allocation, which exceeds the Level Zero
    per-allocation limit even with 16.17 GiB free.
    """
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id, dtype="auto", low_cpu_mem_usage=True, use_safetensors=True
    ).to(device)
    if model.dtype != dtype:
        model = model.to(dtype)
        if device == "xpu":
            torch.xpu.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()
    model.eval()
    return model


def decode_audio(path: Path) -> np.ndarray:
    """Decode any FFmpeg-supported input to mono, 16 kHz float32 samples."""
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "pipe:1",
    ]
    try:
        result = subprocess.run(command, check=True, capture_output=True)
    except FileNotFoundError as error:
        raise RuntimeError("ffmpeg is required but was not found") from error
    except subprocess.CalledProcessError as error:
        details = error.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg could not decode {path}: {details}") from error
    return np.frombuffer(result.stdout, dtype=np.float32).copy()


def transcribe_chunks(
    audio: np.ndarray,
    processor,
    model,
    device: str,
    dtype: torch.dtype,
    chunk_seconds: float,
) -> str:
    """Transcribe consecutive chunks and join their decoded text."""
    chunk_size = int(chunk_seconds * SAMPLE_RATE)
    texts: list[str] = []
    total = max(1, (len(audio) + chunk_size - 1) // chunk_size)

    for index, start in enumerate(range(0, len(audio), chunk_size), start=1):
        chunk = audio[start : start + chunk_size]
        inputs = processor(
            chunk,
            sampling_rate=SAMPLE_RATE,
            return_attention_mask=True,
            return_tensors="pt",
        )
        input_features = inputs.input_features.to(device=device, dtype=dtype)
        attention_mask = getattr(inputs, "attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        print(f"Transcribing chunk {index}/{total}...", flush=True)
        with torch.inference_mode():
            generated = model.generate(
                input_features,
                attention_mask=attention_mask,
                language="de",
                task="transcribe",
            )
        text = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
        if text:
            texts.append(text)

    return " ".join(texts)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transcribe Swiss German speech to Standard German with a Hugging Face Whisper model."
    )
    parser.add_argument("input_file", help="Audio/video file supported by FFmpeg")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model ID")
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cpu", "cuda", "mps", "xpu"]
    )
    parser.add_argument("--chunk-seconds", type=float, default=30.0)
    parser.add_argument("-o", "--output", help="Output text file")
    args = parser.parse_args()

    input_path = Path(args.input_file)
    if not input_path.is_file():
        parser.error(f"input file not found: {input_path}")
    if args.chunk_seconds <= 0 or args.chunk_seconds > 30:
        parser.error("--chunk-seconds must be greater than 0 and no more than 30")

    try:
        device, dtype = select_device(args.device)
    except ValueError as error:
        parser.error(str(error))

    output_path = Path(args.output) if args.output else Path(
        f"{input_path.stem}_swiss_german_transcript.txt"
    )

    print(f"Loading {args.model} on {device} ({dtype})...")
    started = time.perf_counter()
    processor = AutoProcessor.from_pretrained(args.model)
    model = load_speech_model(args.model, device, dtype)

    try:
        audio = decode_audio(input_path)
        transcript = transcribe_chunks(
            audio, processor, model, device, dtype, args.chunk_seconds
        )
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(transcript, encoding="utf-8")
    elapsed = time.perf_counter() - started
    print(f"Transcript: {transcript}")
    print(f"Saved to: {output_path}")
    print(f"Completed in {elapsed:.1f} seconds")


if __name__ == "__main__":
    main()
