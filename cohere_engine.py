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
from pathlib import Path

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
            chunk_from = (offset + chunk_start) / SAMPLE_RATE
            chunk_to = (offset + chunk_end) / SAMPLE_RATE
            text, truncated, chunk_words = self._chunk_words(
                span[chunk_start:chunk_end], chunk_from, chunk_to, language
            )
            reason = suspect_reason(text, chunk_to - chunk_from, truncated)
            if reason:
                self.suspects.append(Suspect(chunk_from, chunk_to, reason, text))
            words.extend(chunk_words)
        return words

    def _chunk_words(
        self, chunk: np.ndarray, start: float, end: float, language: str
    ) -> tuple[str, bool, list[tuple[str, float, float]]]:
        """Text of one chunk, whether it hit the token limit, and its timed words."""
        text, truncated = self._generate(chunk, language)
        return text, truncated, spread_words(text, start, end)


COHERE2_MODEL = "CohereLabs/cohere-transcribe-2.0"
# Keeps fillers ("äh") and repeated words; "clean" drops them, which suits dictation
COHERE2_TRANSCRIPT_MODE = "verbatim"


class Cohere2Transcriber(CohereTranscriber):
    """Cohere Transcribe 2.0, with word times from its own alignment heads.

    Needs transformers with ``cohere_asr_v2`` (on main, in no release yet) and
    torchaudio. Run it per speaker turn (``--speakers``): on a chunk holding two
    voices it was seen to transcribe only one (mds/OPEN_POINTS.md, section I).

    Word times come from the word boundary head (10 ms), refined from the CTC
    head's 80 ms frames. Cohere has evaluated them on English, French and Dutch
    only.
    """

    def __init__(self, model_id: str, device: str, dtype: torch.dtype):
        super().__init__(model_id, device, dtype)
        # The aligner has its own vocabulary in alignment_tokenizer/. Loaded by
        # name with HF_HUB_OFFLINE=1, transformers fails to find it and silently
        # falls back to the main tokenizer, which gives wrong word times. Load
        # it from the local snapshot instead. (The fallback warning still prints
        # while the processor loads; the tokenizer is replaced right here.)
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        root = Path(model_id)
        if not root.is_dir():
            root = Path(snapshot_download(model_id, allow_patterns=["alignment_tokenizer/*"]))
        self.processor.alignment_tokenizer = AutoTokenizer.from_pretrained(
            root / "alignment_tokenizer"
        )

    def _inputs(self, audio: np.ndarray, language: str):
        inputs = self.processor.apply_transcription_request(
            audio, language=language, transcript_mode=COHERE2_TRANSCRIPT_MODE
        )
        return inputs.to(self.device, dtype=self.dtype)

    def _generate(self, audio: np.ndarray, language: str) -> tuple[str, bool]:
        inputs = self._inputs(audio, language)
        with torch.inference_mode():
            generated = self.model.generate(**inputs)
        text = self.processor.decode(
            generated, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"]
        )
        return (text[0] if isinstance(text, list) else text).strip(), self._truncated(generated)

    def _chunk_words(
        self, chunk: np.ndarray, start: float, end: float, language: str
    ) -> tuple[str, bool, list[tuple[str, float, float]]]:
        inputs = self._inputs(chunk, language)
        with torch.inference_mode():
            # The checkpoint's generation config caps the output at 512 tokens
            # (MAX_NEW_TOKENS); passing max_new_tokens too warns on every chunk.
            out = self.model.generate(**inputs, return_alignment_logits=True)
        rows = self.processor.decode(out.sequences, skip_special_tokens=True)
        aligned = self.processor.align_word_timestamps(
            rows, out.alignment_logits, inputs["attention_mask"], language=language,
            audio_chunk_index=inputs["audio_chunk_index"],
        )
        aligned = aligned[0] if isinstance(aligned, list) else aligned
        text = aligned["text"].strip()
        return text, self._truncated(out.sequences), timed_words(text, aligned, start, end)


def timed_words(
    text: str, aligned: dict, start: float, end: float
) -> list[tuple[str, float, float]]:
    """Every word of ``text`` with a time, shifted by ``start`` and kept in ``[start, end]``.

    ``align_word_timestamps`` leaves out words without a CTC label (punctuation
    alone) and lists words it could not time; those are spread over the gap
    between their timed neighbours, so no text is lost. If the aligned words do
    not match the text one for one, the whole chunk falls back to spread_words.
    """
    timed = [(w["text"], w["timestamp"]) for w in aligned.get("chunks", [])]
    untimed = {w["index"]: w["text"] for w in aligned.get("unaligned_words") or []}
    slots: list[tuple[str, tuple[float, float] | None]] = []
    it = iter(timed)
    for index in range(len(timed) + len(untimed)):
        if index in untimed:
            slots.append((untimed[index], None))
        else:
            word, (s, e) = next(it)
            slots.append((word, (start + s, start + e)))
    tokens = text.split()
    if [word for word, _ in slots] != tokens:
        # e.g. a punctuation-only token that was left out: keep the timed
        # words in place and give each untimed token a share of its gap
        slots = _merge_untimed(tokens, slots)
        if slots is None:
            return spread_words(text, start, end)
    words: list[tuple[str, float, float]] = []
    index = 0
    while index < len(slots):
        word, times = slots[index]
        if times is not None:
            s, e = max(start, min(times[0], end)), max(start, min(times[1], end))
            words.append((word, s, max(s, e)))
            index += 1
            continue
        run_end = index
        while run_end < len(slots) and slots[run_end][1] is None:
            run_end += 1
        gap_from = words[-1][2] if words else start
        gap_to = slots[run_end][1][0] if run_end < len(slots) else end
        gap_to = max(gap_from, min(gap_to, end))
        words.extend(spread_words(" ".join(w for w, _ in slots[index:run_end]), gap_from, gap_to))
        index = run_end
    return words


def _merge_untimed(
    tokens: list[str], slots: list[tuple[str, tuple[float, float] | None]]
) -> list[tuple[str, tuple[float, float] | None]] | None:
    """Walk ``tokens`` and take times from ``slots`` where the word matches."""
    merged: list[tuple[str, tuple[float, float] | None]] = []
    position = 0
    for token in tokens:
        if position < len(slots) and slots[position][0] == token:
            merged.append(slots[position])
            position += 1
        else:
            merged.append((token, None))
    return merged if position == len(slots) else None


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
