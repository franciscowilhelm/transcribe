"""Hugging Face Whisper backend shared by transcribe.py and the harnesses.

The command-line entry point is ``transcribe.py`` (its default engine).
"""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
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


def warn_if_cuda_torch_missing() -> None:
    """Explain why an NVIDIA machine is running on CPU.

    On Windows, torch with CUDA comes only from ``uv sync --extra cuda``. Any
    ``uv sync`` or ``uv run`` without that extra reinstalls the CPU-only PyPI
    build, after which everything silently falls back to CPU. On Linux the PyPI
    torch wheel already carries CUDA, so a CPU-only torch there means a custom
    index replaced it.
    """
    if torch.cuda.is_available() or shutil.which("nvidia-smi") is None:
        return
    if sys.platform == "win32":
        fix = (
            "  Fix: uv sync --extra cuda, then run with `uv run --extra cuda ...`\n"
            "  (or set UV_NO_SYNC=1 so a plain `uv run` stops reinstalling CPU torch)."
        )
    else:
        fix = (
            "  Fix: reinstall this environment with `uv sync --reinstall-package torch`\n"
            "  so the CUDA build from PyPI replaces the CPU-only one."
        )
    print(
        f"! NVIDIA GPU found, but torch {torch.__version__} has no CUDA, so this runs on CPU.\n"
        + fix,
        flush=True,
    )


def select_device(
    requested: str, dtype: torch.dtype | None = None
) -> tuple[str, torch.dtype]:
    """Choose an available Transformers device and a suitable inference dtype.

    Pass ``dtype`` to override the per-device default.

    CUDA defaults to bf16 where the GPU supports it (RTX 30xx and newer),
    otherwise fp16; MPS uses fp16.

    XPU defaults to fp32, unlike CUDA and MPS. Xe-LPG has no bf16 support and
    no XMX matrix units, so fp16 buys no matmul throughput there; measured, it
    was both slower than fp32 (7.07 vs 5.66 s per 30 s window) and the only
    configuration carrying a precision risk against the bf16 checkpoint. See
    mds/OPEN_POINTS.md section G.
    """
    requested = requested.lower()
    if requested in {"auto", "cuda"}:
        warn_if_cuda_torch_missing()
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
        if requested == "cuda" and torch.cuda.is_bf16_supported():
            # Ampere (RTX 30xx) and newer: run in the checkpoints' own bf16,
            # with no cast and none of fp16's overflow risk.
            dtype = torch.bfloat16
        elif requested in {"cuda", "mps"}:
            dtype = torch.float16
        else:
            dtype = torch.float32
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
    """Group timestamped tokens into ``(text, start, end)`` words.

    Works for Whisper's byte-level BPE and for SentencePiece vocabularies
    (Cohere), whose single-token decode drops the "▁" word-start marker.
    """
    special_ids = set(tokenizer.all_special_ids)
    pieces: list[tuple[str, float]] = []
    for token_id, timestamp in zip(token_ids, timestamps):
        if token_id in special_ids or not math.isfinite(timestamp):
            continue
        piece = tokenizer.decode(
            [token_id], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        if piece and not piece[:1].isspace() and hasattr(tokenizer, "convert_ids_to_tokens"):
            token = tokenizer.convert_ids_to_tokens(token_id)
            if isinstance(token, str) and token.startswith("▁"):
                piece = " " + piece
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


def cross_attentions(model, encoder_outputs, sequence: torch.Tensor) -> list[torch.Tensor]:
    """Cross-attention weights for ``sequence``, one ``(heads, tokens, frames)``
    CPU tensor per decoder layer.

    One teacher-forced decoder pass after decoding, reusing the chunk's encoder
    output so only the small decoder runs with eager attention. Transformers'
    ``return_token_timestamps`` records the same weights at every decoding
    step instead, which forces eager attention on the whole model: ~4.5x
    slower than plain decoding (38.7 s vs 8.5 s for 4 min of audio on MPS),
    and it leaves the model in eager mode afterwards.
    """
    previous = model.config._attn_implementation
    model.set_attn_implementation("eager")
    try:
        with torch.inference_mode():
            outputs = model(
                encoder_outputs=encoder_outputs,
                decoder_input_ids=sequence[None, :-1],
                output_attentions=True,
            )
    finally:
        model.set_attn_implementation(previous)
    # Small; the median filter's sort is slow on MPS.
    return [layer[0].float().cpu() for layer in outputs.cross_attentions]


def dtw_token_times(
    weights: torch.Tensor,
    num_prompt_tokens: int,
    num_encoder_frames: int,
    seconds_per_frame: float,
    median_filter_width: int = 7,
) -> list[float]:
    """Whisper-style DTW over ``(heads, tokens, frames)`` attention weights.

    Returns a chunk-relative start time for every token of the sequence the
    weights came from (one more than ``weights`` has rows).
    """
    from transformers.models.whisper.generation_whisper import (
        _dynamic_time_warping,
        _median_filter,
    )

    length = weights.shape[1] + 1
    # Drop the prompt rows and the padded tail of the audio.
    weights = weights[:, num_prompt_tokens:, : max(1, num_encoder_frames)]
    if weights.shape[1] == 0:
        return [0.0] * length

    std, mean = torch.std_mean(weights, dim=-2, keepdim=True, unbiased=False)
    weights = (weights - mean) / std
    weights = _median_filter(weights, median_filter_width).mean(dim=0)
    text_indices, time_indices = _dynamic_time_warping(-weights.double().numpy())
    jumps = np.pad(np.diff(text_indices), (1, 0), constant_values=1).astype(bool)
    times = (time_indices[jumps] * seconds_per_frame).tolist()
    # Prompt tokens sit at 0; the final token (usually EOS) is never an input,
    # so it repeats the last aligned time.
    return [0.0] * num_prompt_tokens + times + times[-1:]


def align_tokens(
    model,
    encoder_outputs,
    sequence: torch.Tensor,
    num_prompt_tokens: int,
    num_encoder_frames: int,
    alignment_heads: list[tuple[int, int]],
    seconds_per_frame: float,
    median_filter_width: int = 7,
) -> list[float]:
    """Return a chunk-relative start time (seconds) for every token in ``sequence``."""
    layers = cross_attentions(model, encoder_outputs, sequence)
    weights = torch.stack([layers[layer][head] for layer, head in alignment_heads])
    return dtw_token_times(
        weights, num_prompt_tokens, num_encoder_frames, seconds_per_frame, median_filter_width
    )


def count_prompt_tokens(tokenizer, sequence: torch.Tensor) -> int:
    """Number of leading special (forced prompt) tokens in a generated sequence."""
    special_ids = set(tokenizer.all_special_ids)
    count = 0
    for token_id in sequence.tolist():
        if token_id not in special_ids:
            break
        count += 1
    return count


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

    Decoding is the same greedy pass as :func:`transcribe_chunks`; word times
    come from :func:`align_tokens` rather than predicted timestamp tokens,
    which the Swiss German fine-tunes place seconds off and past the end of
    the audio.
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
        input_features = inputs.input_features.to(device=device, dtype=dtype)
        print(f"Transcribing chunk {index}/{total}...", flush=True)
        with torch.inference_mode():
            encoder_outputs = model.get_encoder()(input_features)
            sequence = model.generate(
                input_features,
                encoder_outputs=encoder_outputs,
                attention_mask=inputs.attention_mask.to(device),
                language=language,
                task="transcribe",
                condition_on_prev_tokens=False,
                num_beams=1,
            )[0]
        # generate() returns the forced prompt (<|startoftranscript|>,
        # language, task, <|notimestamps|>) ahead of the text tokens.
        timestamps = align_tokens(
            model,
            encoder_outputs,
            sequence,
            count_prompt_tokens(processor.tokenizer, sequence),
            # Whisper encoder frames are 20 ms: two 10 ms mel frames.
            len(chunk) // (SAMPLE_RATE // 100) // 2,
            model.generation_config.alignment_heads,
            0.02,
            model.config.median_filter_width,
        )
        words.extend(
            tokens_to_words(
                processor.tokenizer,
                sequence.tolist(),
                timestamps,
                start / SAMPLE_RATE,
                (start + len(chunk)) / SAMPLE_RATE,
            )
        )
    return words
