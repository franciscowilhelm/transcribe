"""Cohere Transcribe engine (not a Whisper derivative).

Plain text only for now: Cohere Transcribe has no timestamp output and no
published alignment heads, so it cannot feed subtitles or ``--speakers`` yet.
Its processor splits long audio itself, at the quietest point near each 35 s
boundary rather than at hard 30 s cuts.
"""

from __future__ import annotations

import numpy as np
import torch

from hf_transcribe import SAMPLE_RATE, load_speech_model


COHERE_MODEL = "Flurin17/cohere-transcribe-swiss-german"


class CohereTranscriber:
    """Load a Cohere Transcribe checkpoint once and transcribe many inputs."""

    def __init__(self, model_id: str, device: str, dtype: torch.dtype):
        from transformers import AutoProcessor

        self.device = device
        self.dtype = dtype
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = load_speech_model(model_id, device, dtype)

    def transcribe(self, audio: np.ndarray, language: str = "de") -> str:
        inputs = self.processor(
            audio, sampling_rate=SAMPLE_RATE, language=language, return_tensors="pt"
        )
        # Per-chunk bookkeeping for decode(); not a model input.
        audio_chunk_index = inputs.pop("audio_chunk_index", None)
        inputs = inputs.to(self.device)
        inputs["input_features"] = inputs["input_features"].to(self.dtype)
        with torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=512)
        text = self.processor.decode(
            generated,
            skip_special_tokens=True,
            audio_chunk_index=audio_chunk_index,
            language=language,
        )
        return text[0] if isinstance(text, list) else text
