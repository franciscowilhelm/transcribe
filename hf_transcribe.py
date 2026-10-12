"""Hugging Face Whisper backend shared by transcribe.py and the harnesses.

The command-line entry point is ``transcribe.py`` (its default engine).
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path
from typing import Any

import xpu_runtime  # noqa: F401  - must precede torch; see its docstring
import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq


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
        "-nostdin",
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


def tokens_to_words(
    tokenizer: Any,
    token_ids: list[int],
    timestamps: list[float],
    chunk_offset: float,
    chunk_end: float,
) -> list[tuple[str, float, float]]:
    """Group timestamped Whisper BPE tokens into ``(text, start, end)`` words."""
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
        # The Swiss German fine-tunes often emit "Technik.Frau" with no space
        # after sentence punctuation; treat a capital after it as a new word.
        sentence_break = current_text.endswith((".", "?", "!")) and piece[:1].isupper()
        if (piece[:1].isspace() or sentence_break) and current_text.strip():
            grouped.append((current_text.strip(), current_start, start))
            current_text = ""
        if not current_text:
            current_start = start
        current_text += piece
    if current_text.strip():
        grouped.append((current_text.strip(), current_start, chunk_end))
    return [(text, start, max(start, end)) for text, start, end in grouped]


def transcribe_words(
    audio: np.ndarray,
    processor,
    model,
    device: str,
    dtype: torch.dtype,
    chunk_seconds: float = 30.0,
    language: str | None = "de",
) -> list[tuple[str, float, float]]:
    """Transcribe consecutive chunks into ``(text, start, end)`` words.

    Word times come from cross-attention alignment (``return_token_timestamps``)
    rather than predicted timestamp tokens, so decoding is the same greedy pass
    as :func:`transcribe_chunks`. The Swiss German fine-tunes place timestamp
    tokens seconds off and past the end of the audio; alignment does not.
    """
    chunk_size = int(chunk_seconds * SAMPLE_RATE)
    total = max(1, (len(audio) + chunk_size - 1) // chunk_size)
    words: list[tuple[str, float, float]] = []

    for index, start in enumerate(range(0, len(audio), chunk_size), start=1):
        chunk = audio[start : start + chunk_size]
        inputs = processor(
            chunk,
            sampling_rate=SAMPLE_RATE,
            return_attention_mask=True,
            return_tensors="pt",
        )
        print(f"Transcribing chunk {index}/{total}...", flush=True)
        with torch.inference_mode():
            generated = model.generate(
                inputs.input_features.to(device=device, dtype=dtype),
                attention_mask=inputs.attention_mask.to(device),
                language=language,
                task="transcribe",
                condition_on_prev_tokens=False,
                return_token_timestamps=True,
                return_dict_in_generate=True,
                num_beams=1,
            )
        words.extend(
            tokens_to_words(
                processor.tokenizer,
                generated["sequences"][0].detach().cpu().tolist(),
                generated["token_timestamps"][0].detach().cpu().tolist(),
                start / SAMPLE_RATE,
                (start + len(chunk)) / SAMPLE_RATE,
            )
        )
    return words
