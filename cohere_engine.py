"""Cohere Transcribe engine (not a Whisper derivative).

Cohere Transcribe emits no timestamps and has no published alignment heads, so
times come from the audio spans it is given rather than from the model:

- without speakers, the recording is cut at the quietest point near every
  35 s boundary (the processor's own chunking) and each chunk is transcribed;
- with ``--speakers``, each diarized speaker turn is transcribed on its own,
  so speaker and turn times come straight from diarization. A short turn by
  someone else inside a speaker's talk ("Mhm.") does not cut that talk in two:
  see ``bridge_interjections``.

Within a span, word times are spread in proportion to word length. They are
estimates, good enough to split subtitle cues; span boundaries are exact.
"""

from __future__ import annotations

import math
import re
import zlib
from dataclasses import dataclass, field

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

# A turn this short, between two turns of one other speaker, is an interjection
INTERJECTION_SECONDS = 1.0
# Most time from the end of the talk before an interjection to the talk after it
MAX_BRIDGE_SECONDS = 3.0
# Words an interjection may consist of without being flagged for checking
BACKCHANNEL_WORDS = {
    "ah", "aha", "ach", "also", "echt", "eben", "ehm", "ein", "genau", "gut", "hm", "hmm",
    "ja", "jaja", "jo", "klar", "mhm", "mm", "nein", "nee", "ne", "oh", "ok", "okay",
    "richtig", "schon", "so", "stimmt", "super", "verstanden", "voll", "wow", "ähm", "äh",
}
MUTE_RAMP_SECONDS = 0.01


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
        self,
        audio: np.ndarray,
        start: float,
        end: float,
        language: str = "de",
        mute: list[tuple[float, float]] = (),
    ) -> list[tuple[str, float, float]]:
        """Timed words for ``audio[start:end]`` (seconds), with spread-out word times.

        Stretches in ``mute`` (seconds in the recording) are silenced first.
        """
        offset = int(start * SAMPLE_RATE)
        span = mute_audio(audio[offset : int(end * SAMPLE_RATE)], mute, start)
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


def mute_audio(
    samples: np.ndarray, stretches: list[tuple[float, float]], offset: float
) -> np.ndarray:
    """A copy of ``samples`` (starting at ``offset`` s) with ``stretches`` silenced.

    Edges fade over 10 ms so the cut adds no click.
    """
    if not stretches:
        return samples
    gain = np.ones(len(samples), dtype=np.float32)
    for start, end in stretches:
        first = max(0, int((start - offset) * SAMPLE_RATE))
        gain[first : max(first, int((end - offset) * SAMPLE_RATE))] = 0.0
    ramp = int(MUTE_RAMP_SECONDS * SAMPLE_RATE)
    if ramp > 1:
        kernel = np.ones(ramp, dtype=np.float32) / ramp
        padded = np.pad(gain, ramp, mode="edge")  # no fade at the span's own ends
        smoothed = np.convolve(padded, kernel, mode="same")[ramp:-ramp]
        gain = np.minimum(gain, smoothed)
    return (samples * gain).astype(samples.dtype, copy=False)


@dataclass
class Span:
    """A stretch of audio to transcribe as one speaker's turn."""

    start: float
    end: float
    speaker: str
    mute: list[tuple[float, float]] = field(default_factory=list)
    interjection: bool = False


def bridge_interjections(
    spans: list[tuple[float, float, str]],
    max_seconds: float = INTERJECTION_SECONDS,
    max_bridge: float = MAX_BRIDGE_SECONDS,
) -> list[Span]:
    """Keep a speaker's talk in one piece across someone else's short turn.

    A turn of at most ``max_seconds`` between two turns of one other speaker,
    whose talk resumes within ``max_bridge`` seconds, is an interjection. The
    talk around it becomes one span with the interjection silenced, so no word
    is cut at its edges and the model keeps the sentence's context; the
    interjection is still transcribed on its own. Interjections follow the span
    they sit in, so sort the words by time afterwards.
    """
    result: list[Span] = []
    host: Span | None = None  # the span the next turn joins, after an interjection
    for index, (start, end, speaker) in enumerate(spans):
        if host is not None and host.speaker == speaker:
            host.end = end
            host = None
            continue
        host = None
        following = spans[index + 1] if index + 1 < len(spans) else None
        before = next((span for span in reversed(result) if not span.interjection), None)
        if (
            end - start <= max_seconds
            and before is not None
            and following is not None
            and following[2] == before.speaker != speaker
            and following[0] - before.end <= max_bridge
        ):
            before.mute.append((start, end))
            result.append(Span(start, end, speaker, interjection=True))
            host = before
            continue
        result.append(Span(start, end, speaker))
    return result


def place_interjections(
    host: list[tuple[str, float, float]],
    interjections: list[list[tuple[str, float, float]]],
    reach: int = 4,
) -> list[tuple[int, tuple[str, float, float]]]:
    """Put each interjection's words between the host's words.

    Word times inside a span are spread estimates, so an interjection placed by
    time alone lands mid-sentence. It goes after the host word, within
    ``reach`` words of its estimated place, that ends a sentence or clause
    nearest to it (a sentence end counting one word nearer), else at the
    estimate. Returns ``(source, word)`` pairs:
    -1 for host words, otherwise the interjection's index.
    """
    slots: dict[int, list[int]] = {}
    for number, words in enumerate(interjections):
        if not words:
            continue
        estimate = sum(start < words[0][1] for _, start, _ in host)
        candidates = range(max(0, estimate - reach), min(len(host), estimate + reach) + 1)

        def ends_with(position: int, marks: str) -> bool:
            return position == 0 or host[position - 1][0].endswith(tuple(marks))

        # A sentence end counts one word nearer than a clause end
        scored = [
            (abs(p - estimate) - (1 if ends_with(p, ".?!") else 0), p)
            for p in candidates if ends_with(p, ".?!,;:–-")
        ]
        if scored:
            estimate = min(scored)[1]
        slots.setdefault(estimate, []).append(number)
    result: list[tuple[int, tuple[str, float, float]]] = []
    for position in range(len(host) + 1):
        for number in slots.get(position, []):
            result += [(number, word) for word in interjections[number]]
        if position < len(host):
            result.append((-1, host[position]))
    return result


def is_backchannel(text: str) -> bool:
    """True if ``text`` holds only listener words such as "Mhm", "Ja" or "Genau"."""
    words = re.findall(r"\w+", text.casefold())
    return all(word in BACKCHANNEL_WORDS for word in words)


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
