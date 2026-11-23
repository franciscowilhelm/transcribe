"""Granite Speech Plus engine (Apple Silicon only, via mlx-audio).

Selected with ``transcribe.py --engine granite``. Granite emits its own word
timestamps as ``word [T:centiseconds]`` tags.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from hf_transcribe import SAMPLE_RATE


GRANITE_MODEL = "ibm-granite/granite-speech-4.1-2b-plus"
GRANITE_CHUNK_SECONDS = 240.0
GRANITE_TIMESTAMP_PROMPT = (
    "Timestamps: Transcribe the speech. After each word, add a timestamp tag "
    "showing the end time in centiseconds, e.g. hello [T:45] world [T:82]"
)


def granite_timestamped_words(
    text: str, chunk_offset: float, chunk_end: float
) -> list[tuple[str, float, float]]:
    """Parse Granite Plus ``word [T:centiseconds]`` timestamp output."""
    words: list[tuple[str, float, float]] = []
    previous_end = chunk_offset
    for raw_text, centiseconds in re.findall(r"(.*?)\s*\[T:(\d+)\]", text):
        end = min(chunk_end, chunk_offset + int(centiseconds) / 100.0)
        end = max(previous_end, end)
        word_text = raw_text.strip()
        if word_text and word_text != "_":
            words.append((word_text, previous_end, end))
        previous_end = end
    return words


def patch_mlx_audio_granite_plus_encoder() -> None:
    """Add the intermediate-layer concatenation missing in mlx-audio 0.4.7.

    Granite Speech Plus declares a 2048-wide projector input made from encoder
    layer 3 concatenated with the final 1024-wide state. mlx-audio 0.4.7
    ignores ``cat_hidden_layers`` and otherwise fails with an addmm shape error.
    Later versions (seen in 0.6.7) concatenate the layers themselves and are
    left alone.
    """
    import mlx.core as mx
    from mlx_audio.stt.models.granite_speech.config import EncoderConfig
    from mlx_audio.stt.models.granite_speech.granite_speech import CTCEncoder

    if getattr(CTCEncoder, "_granite_plus_compat", False):
        return
    if "cat_hidden_layers" in getattr(EncoderConfig, "__annotations__", {}):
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


def granite_words(audio: np.ndarray, model_id: str = GRANITE_MODEL) -> list[tuple[str, float, float]]:
    """Transcribe with Granite Speech Plus through MLX on Apple Silicon."""
    try:
        from mlx_audio.stt import load
    except ImportError as error:
        raise RuntimeError("mlx-audio is not installed; run `uv sync`") from error

    patch_mlx_audio_granite_plus_encoder()
    model = load(model_id)
    model.encoder._projector_encoder_hidden_size = (
        model.config.projector_config.encoder_hidden_size
    )
    chunk_size = int(GRANITE_CHUNK_SECONDS * SAMPLE_RATE)
    words: list[tuple[str, float, float]] = []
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
            print(f"Warning: Granite chunk {chunk_index} returned no parseable word timestamps")
        words.extend(chunk_words)
    return words
