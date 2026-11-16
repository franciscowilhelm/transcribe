"""Cohere Transcribe engine (not a Whisper derivative).

Cohere Transcribe emits no timestamps and has no published alignment heads, so
times come from the audio spans it is given rather than from the model:

- without speakers, the recording is cut at the quietest point near every
  35 s boundary (the processor's own chunking) and each chunk is transcribed;
- with ``--speakers``, each pyannote speaker turn is transcribed on its own,
  so speaker and turn times come straight from diarization.

Within a span, word times are spread in proportion to word length. They are
estimates, good enough to split subtitle cues; span boundaries are exact.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

import numpy as np
import torch

from hf_transcribe import SAMPLE_RATE, load_speech_model


COHERE_MODEL = "Flurin17/cohere-transcribe-swiss-german"
MAX_NEW_TOKENS = 512

# Thresholds for suspect_reason(). The compression ratio is Whisper's own
# default; the speaking rate is a guess with headroom (the demo interview runs
# at ~15 characters per second) and has not been calibrated on real interviews.
MAX_COMPRESSION_RATIO = 2.4
MAX_CHARS_PER_SECOND = 30.0


@dataclass
class Suspect:
    """A stretch of transcript that should be checked against the audio."""

    start: float
    end: float
    reason: str
    text: str


def suspect_reason(text: str, seconds: float, truncated: bool = False) -> str | None:
    """Why ``text`` is implausible for ``seconds`` of audio, or None.

    Catches decoding that ran away: a repetition loop, or far more text than
    the audio can hold. It cannot catch a wrong guess of plausible length.
    """
    if truncated:
        return f"decoding hit the {MAX_NEW_TOKENS}-token limit without finishing"
    data = text.encode("utf-8")
    if data:
        ratio = len(data) / len(zlib.compress(data))
        if ratio > MAX_COMPRESSION_RATIO:
            return f"repetitive text (compression ratio {ratio:.1f})"
    # The 1 s floor keeps a few words on a very short turn from tripping this.
    rate = len(text) / max(seconds, 1.0)
    if rate > MAX_CHARS_PER_SECOND:
        return f"too much text for the audio ({rate:.0f} characters per second)"
    return None


class CohereTranscriber:
    """Load a Cohere Transcribe checkpoint once and transcribe many inputs."""

    def __init__(self, model_id: str, device: str, dtype: torch.dtype):
        from transformers import AutoProcessor

        self.device = device
        self.dtype = dtype
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = load_speech_model(model_id, device, dtype)
        # Filled by transcribe_span(); see suspect_reason().
        self.suspects: list[Suspect] = []

    def transcribe(self, audio: np.ndarray, language: str = "de") -> str:
        return self._generate(audio, language)[0]

    def _generate(self, audio: np.ndarray, language: str) -> tuple[str, bool]:
        """Text for ``audio``, and whether decoding stopped at the token limit."""
        inputs = self.processor(
            audio, sampling_rate=SAMPLE_RATE, language=language, return_tensors="pt"
        )
        # Per-chunk bookkeeping for decode(); not a model input.
        audio_chunk_index = inputs.pop("audio_chunk_index", None)
        inputs = inputs.to(self.device)
        inputs["input_features"] = inputs["input_features"].to(self.dtype)
        with torch.inference_mode():
            generated = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)
        text = self.processor.decode(
            generated,
            skip_special_tokens=True,
            audio_chunk_index=audio_chunk_index,
            language=language,
        )
        return (text[0] if isinstance(text, list) else text).strip(), self._truncated(generated)

    def _truncated(self, generated: torch.Tensor) -> bool:
        """True if any generated row ends without an end-of-sequence token."""
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            return False
        eos_ids = torch.as_tensor([eos] if isinstance(eos, int) else eos, device=generated.device)
        return not bool(torch.isin(generated, eos_ids).any(dim=-1).all())

    def quiet_chunks(self, audio: np.ndarray) -> list[tuple[int, int]]:
        """Sample ranges of at most 35 s, cut at the quietest point near each boundary."""
        splitter = self.processor.feature_extractor._split_audio_chunks_energy
        ranges: list[tuple[int, int]] = []
        start = 0
        for chunk in splitter(torch.from_numpy(audio)):
            ranges.append((start, start + len(chunk)))
            start += len(chunk)
        return ranges

    def transcribe_span(
        self, audio: np.ndarray, start: float, end: float, language: str = "de"
    ) -> list[tuple[str, float, float]]:
        """Timed words for ``audio[start:end]`` (seconds), with spread-out word times."""
        offset = int(start * SAMPLE_RATE)
        span = audio[offset : int(end * SAMPLE_RATE)]
        words: list[tuple[str, float, float]] = []
        for chunk_start, chunk_end in self.quiet_chunks(span):
            text, truncated = self._generate(span[chunk_start:chunk_end], language)
            chunk_from = (offset + chunk_start) / SAMPLE_RATE
            chunk_to = (offset + chunk_end) / SAMPLE_RATE
            reason = suspect_reason(text, chunk_to - chunk_from, truncated)
            if reason:
                self.suspects.append(Suspect(chunk_from, chunk_to, reason, text))
            words.extend(spread_words(text, chunk_from, chunk_to))
        return words


def spread_words(text: str, start: float, end: float) -> list[tuple[str, float, float]]:
    """Spread ``text``'s words over ``[start, end]`` in proportion to their length."""
    tokens = text.split()
    weights = [len(token) + 1 for token in tokens]
    total = sum(weights)
    words: list[tuple[str, float, float]] = []
    cursor = start
    for token, weight in zip(tokens, weights):
        duration = (end - start) * weight / total
        words.append((token, cursor, cursor + duration))
        cursor += duration
    return words


def speaker_spans(
    intervals, max_gap: float = 1.0, padding: float = 0.15, min_seconds: float = 0.2
) -> list[tuple[float, float, str]]:
    """Merge a speaker's consecutive diarization intervals into spans to transcribe.

    Intervals of the same speaker less than ``max_gap`` apart are joined so a
    sentence is not cut at every breath. Each span is padded by ``padding``,
    but never past the neighbouring interval, so word onsets are not clipped;
    spans shorter than ``min_seconds`` are dropped.
    """
    merged: list[list] = []
    for interval in sorted(intervals, key=lambda item: item.start):
        if merged and merged[-1][2] == interval.speaker and interval.start - merged[-1][1] <= max_gap:
            merged[-1][1] = max(merged[-1][1], interval.end)
        else:
            merged.append([interval.start, interval.end, interval.speaker])
    spans: list[tuple[float, float, str]] = []
    for index, (start, end, speaker) in enumerate(merged):
        previous_end = merged[index - 1][1] if index else 0.0
        next_start = merged[index + 1][0] if index + 1 < len(merged) else math.inf
        start = max(start - padding, previous_end, 0.0)
        end = min(end + padding, next_start)
        if end - start >= min_seconds:
            spans.append((start, end, speaker))
    return spans
