#!/usr/bin/env python3
"""
Transcribe audio/video files with Whisper, Cohere Transcribe, or Granite.

Engines:
  hf   (default) Hugging Face checkpoint, by default the Swiss German fine-tune
       Flurin17/whisper-large-v3-turbo-swiss-german (Swiss German speech ->
       Standard German text). Runs on CUDA, Intel XPU, Apple MPS, or CPU.
  cpp  whisper.cpp (pywhispercpp) with the stock OpenAI models; the better
       choice for languages other than Swiss German. Metal, CUDA, CPU.
  cohere   Cohere Transcribe Swiss German fine-tune; MPS, CUDA, XPU, CPU.
  cohere2  Cohere Transcribe 2.0; needs transformers with cohere_asr_v2
           (the Mac's pinned git build, or the 5.27+ release).
  granite  IBM Granite Speech Plus through mlx-audio (Apple Silicon only).

``--speakers N`` (or ``auto``) adds speaker diarization and labels every line
or subtitle with its speaker. ``--diarizer`` picks NVIDIA Nemotron 3
Diarization (through MLX on Apple Silicon, or Transformers wherever
nemotron3_diarization is available) or pyannote Community-1. The default
follows which of those is installed, not the operating system.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import capabilities
import diarization
from console import force_utf8
from diarization import format_timestamp
from hf_transcribe import DEFAULT_MODEL as HF_DEFAULT_MODEL, SAMPLE_RATE, decode_audio
from pywhispercpp.model import pw


CPP_MODELS = ["tiny", "base", "small", "medium", "large", "large-v3", "turbo"]
CPP_DEFAULT_MODEL = "large-v3"
# Engines that transcribe per span through cohere_engine (suspect checks included)
COHERE_ENGINES = ("cohere", "cohere2")


@dataclass
class Segment:
    start: float  # seconds
    end: float  # seconds
    text: str


AUTO_LANGUAGE_VALUES = {
    "",
    "auto",
    "autodetect",
    "auto-detect",
    "auto detect",
    "detect",
    "none",
}

WHISPER_LANGUAGE_NAMES_BY_CODE = {
    "en": "english",
    "zh": "chinese",
    "de": "german",
    "es": "spanish",
    "ru": "russian",
    "ko": "korean",
    "fr": "french",
    "ja": "japanese",
    "pt": "portuguese",
    "tr": "turkish",
    "pl": "polish",
    "ca": "catalan",
    "nl": "dutch",
    "ar": "arabic",
    "sv": "swedish",
    "it": "italian",
    "id": "indonesian",
    "hi": "hindi",
    "fi": "finnish",
    "vi": "vietnamese",
    "he": "hebrew",
    "uk": "ukrainian",
    "el": "greek",
    "ms": "malay",
    "cs": "czech",
    "ro": "romanian",
    "da": "danish",
    "hu": "hungarian",
    "ta": "tamil",
    "no": "norwegian",
    "th": "thai",
    "ur": "urdu",
    "hr": "croatian",
    "bg": "bulgarian",
    "lt": "lithuanian",
    "la": "latin",
    "mi": "maori",
    "ml": "malayalam",
    "cy": "welsh",
    "sk": "slovak",
    "te": "telugu",
    "fa": "persian",
    "lv": "latvian",
    "bn": "bengali",
    "sr": "serbian",
    "az": "azerbaijani",
    "sl": "slovenian",
    "kn": "kannada",
    "et": "estonian",
    "mk": "macedonian",
    "br": "breton",
    "eu": "basque",
    "is": "icelandic",
    "hy": "armenian",
    "ne": "nepali",
    "mn": "mongolian",
    "bs": "bosnian",
    "kk": "kazakh",
    "sq": "albanian",
    "sw": "swahili",
    "gl": "galician",
    "mr": "marathi",
    "pa": "punjabi",
    "si": "sinhala",
    "km": "khmer",
    "sn": "shona",
    "yo": "yoruba",
    "so": "somali",
    "af": "afrikaans",
    "oc": "occitan",
    "ka": "georgian",
    "be": "belarusian",
    "tg": "tajik",
    "sd": "sindhi",
    "gu": "gujarati",
    "am": "amharic",
    "yi": "yiddish",
    "lo": "lao",
    "uz": "uzbek",
    "fo": "faroese",
    "ht": "haitian creole",
    "ps": "pashto",
    "tk": "turkmen",
    "nn": "nynorsk",
    "mt": "maltese",
    "sa": "sanskrit",
    "lb": "luxembourgish",
    "my": "myanmar",
    "bo": "tibetan",
    "tl": "tagalog",
    "mg": "malagasy",
    "as": "assamese",
    "tt": "tatar",
    "haw": "hawaiian",
    "ln": "lingala",
    "ha": "hausa",
    "ba": "bashkir",
    "jw": "javanese",
    "su": "sundanese",
    "yue": "cantonese",
}

WHISPER_LANGUAGE_ALIASES = {
    "burmese": "my",
    "castilian": "es",
    "flemish": "nl",
    "haitian": "ht",
    "letzeburgesch": "lb",
    "mandarin": "zh",
    "moldavian": "ro",
    "moldovan": "ro",
    "norwegian nynorsk": "nn",
    "panjabi": "pa",
    "pushto": "ps",
    "sinhalese": "si",
    "valencian": "ca",
}


def _language_key(language: str) -> str:
    """Normalize user-facing language names for lookup."""
    return " ".join(
        language.strip().lower().replace("_", " ").replace("-", " ").split()
    )


def supported_language_codes():
    """Return language codes supported by the loaded whisper.cpp backend."""
    return tuple(
        code
        for code in (
            pw.whisper_lang_str(language_id)
            for language_id in range(pw.whisper_lang_max_id() + 1)
        )
        if code
    )


def supported_languages():
    """Return supported languages as (code, name) pairs."""
    return tuple(
        (code, WHISPER_LANGUAGE_NAMES_BY_CODE.get(code, code))
        for code in supported_language_codes()
    )


def normalize_language(language: str | None) -> str | None:
    """
    Normalize a user-provided language code or name for whisper.cpp.

    Returns None for auto-detection.
    """
    if language is None:
        return None

    raw_language = language.strip().lower()
    language_key = _language_key(raw_language)
    if raw_language in AUTO_LANGUAGE_VALUES or language_key in AUTO_LANGUAGE_VALUES:
        return None

    supported_codes = set(supported_language_codes())
    if raw_language in supported_codes:
        return raw_language

    name_to_code = {
        name: code for code, name in WHISPER_LANGUAGE_NAMES_BY_CODE.items()
    }
    name_to_code.update(WHISPER_LANGUAGE_ALIASES)
    language_code = name_to_code.get(language_key)

    if language_code in supported_codes:
        return language_code

    examples = ", ".join(f"{code} ({name})" for code, name in supported_languages()[:12])
    raise ValueError(
        f"Unsupported language '{language}'. Use --list-languages to see all "
        f"supported codes. Examples: {examples}, ..."
    )


def print_supported_languages():
    """Print languages accepted by the transcription backend."""
    print("Supported transcription languages:")
    for code, name in supported_languages():
        print(f"  {code:<4} {name}")
    print("\nUse -l auto or -l none for language auto-detection.")


def check_nvidia_gpu():
    """Check if NVIDIA GPU is available via CUDA."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0 and result.stdout.strip():
            return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return False


def check_metal_gpu():
    """Check if Metal GPU is available (Apple Silicon)."""
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def output_path_for(input_path: Path, suffix: str) -> Path:
    """Place outputs next to the input file, e.g. ``talk.mp4`` -> ``talk_transcript.txt``."""
    return input_path.with_name(f"{input_path.stem}{suffix}")


def words_to_segments(
    words: list[tuple[str, float, float]],
    max_seconds: float = 7.0,
    max_chars: int = 84,
    max_gap: float = 1.0,
) -> list[Segment]:
    """Group timed words into subtitle-sized segments.

    A segment ends after sentence punctuation, before a pause longer than
    ``max_gap``, or before it would exceed ``max_seconds`` or ``max_chars``.
    """
    segments: list[Segment] = []
    current: list[tuple[str, float, float]] = []

    def flush():
        if current:
            text = " ".join(word for word, _, _ in current)
            segments.append(Segment(current[0][1], current[-1][2], text))
            current.clear()

    for word in words:
        text, start, end = word
        if current:
            joined = len(" ".join(w for w, _, _ in current)) + 1 + len(text)
            if (
                start - current[-1][2] > max_gap
                or end - current[0][1] > max_seconds
                or joined > max_chars
            ):
                flush()
        current.append(word)
        if text.endswith((".", "?", "!")):
            flush()
    flush()
    return segments


def transcribe_hf(
    audio,
    model_id: str,
    language: str | None,
    device: str,
    chunk_seconds: float,
) -> list[tuple[str, float, float]]:
    """Transcribe with a Hugging Face Whisper checkpoint into timed words."""
    from transformers import AutoProcessor

    from hf_transcribe import load_speech_model, select_device, transcribe_words

    device, dtype = select_device("mps" if device == "metal" else device)
    print(f"Loading {model_id} on {device} ({dtype})...")
    processor = AutoProcessor.from_pretrained(model_id)
    model = load_speech_model(model_id, device, dtype)
    return transcribe_words(
        audio, processor, model, device, dtype, chunk_seconds, language
    )


def transcribe_cpp(
    audio,
    model_name: str,
    language: str | None,
    device: str,
    word_level: bool = False,
) -> list[tuple[str, float, float]]:
    """Transcribe with whisper.cpp into timed segments, or single words."""
    import _pywhispercpp
    from pywhispercpp.model import Model

    if device == "mps":
        device = "metal"
    # whisper.cpp's GPU backends are fixed when pywhispercpp is compiled; the
    # PyPI wheels are built without CUDA. See docs/setup.md, "NVIDIA (CUDA) support".
    cuda_build = "CUDA" in _pywhispercpp.whisper_print_system_info()
    if device == "auto":
        if check_nvidia_gpu() and cuda_build:
            device = "cuda"
        elif check_metal_gpu():
            device = "metal"
        else:
            if check_nvidia_gpu():
                print("NVIDIA GPU found, but this pywhispercpp build has no CUDA (see docs/setup.md).")
            device = "cpu"
    if device == "cuda" and not check_nvidia_gpu():
        print("✗ CUDA requested but no NVIDIA GPU detected. Falling back to CPU.")
        device = "cpu"
    elif device == "cuda" and not cuda_build:
        print("✗ This pywhispercpp build has no CUDA support (see docs/setup.md). Running on CPU.")
        device = "cpu"
    elif device == "metal" and not check_metal_gpu():
        print("✗ Metal requested but not on Apple Silicon. Falling back to CPU.")
        device = "cpu"
    elif device == "xpu":
        print("✗ whisper.cpp has no Intel XPU support here. Falling back to CPU.")
        device = "cpu"

    print(f"Loading whisper.cpp model {model_name} on {device}...")
    model = Model(model_name, n_threads=8)

    # Anti-loop decoding settings: whisper.cpp otherwise tends to get stuck
    # repeating a line on long files.
    raw_segments = model.transcribe(
        audio,
        language=language,
        n_threads=6,             # Reduced from 8 to lower GPU stress
        # n_processors=4,        # DISABLED: Causes GPU hangs on long files with Metal
        no_context=True,         # Don't carry text context forever
        n_max_text_ctx=64,       # Smaller context window (reduces repetition)
        temperature_inc=0.2,     # Helps escape repetition loops
        no_speech_thold=0.6,     # More conservative no-speech detection
        logprob_thold=-1.0,      # Log probability threshold
        entropy_thold=2.4,       # Entropy threshold for detection
        # One segment per word, for speaker assignment
        **(dict(token_timestamps=True, split_on_word=True, max_len=1) if word_level else {}),
    )
    # pywhispercpp reports times in centiseconds.
    return [
        (seg.text.strip(), seg.t0 / 100.0, seg.t1 / 100.0)
        for seg in raw_segments
        if seg.text.strip()
    ]


def format_as_srt(segments: list[Segment]) -> str:
    """Format segments as SRT subtitles."""
    srt_content = []
    for i, segment in enumerate(segments, start=1):
        start = format_timestamp(segment.start)
        end = format_timestamp(segment.end)
        srt_content.append(f"{i}\n{start} --> {end}\n{segment.text}\n")
    return "\n".join(srt_content)


def format_as_vtt(segments: list[Segment]) -> str:
    """Format segments as WebVTT subtitles."""
    vtt_content = ["WEBVTT\n"]
    for segment in segments:
        start = format_timestamp(segment.start, decimal=".")
        end = format_timestamp(segment.end, decimal=".")
        vtt_content.append(f"{start} --> {end}\n{segment.text}\n")
    return "\n".join(vtt_content)


def format_simple_timestamp(seconds):
    """Convert seconds to simple timestamp format [HH:MM:SS]."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hours > 0:
        return f"[{hours:02d}:{minutes:02d}:{secs:02d}]"
    else:
        return f"[{minutes:02d}:{secs:02d}]"


def format_text_with_timestamps(segments: list[Segment], interval_seconds=30) -> str:
    """Format segments as text with a timestamp marker every ``interval_seconds``."""
    result = []
    next_timestamp_boundary = 0
    current_block = []

    for segment in segments:
        # Check if we've passed one or more timestamp boundaries
        while segment.start >= next_timestamp_boundary:
            if current_block:
                result.append(" ".join(current_block))
                result.append("\n\n")
                current_block = []
            result.append(f"{format_simple_timestamp(next_timestamp_boundary)}\n")
            next_timestamp_boundary += interval_seconds

        current_block.append(segment.text)

    if current_block:
        result.append(" ".join(current_block))

    return "".join(result).strip()


def render_output(
    segments: list[Segment],
    output_format: str,
    add_timestamps: bool,
    timestamp_interval: int,
    language: str | None,
    model: str,
) -> tuple[str, str]:
    """Return ``(file suffix, content)`` for the requested output format."""
    plain_text = " ".join(segment.text for segment in segments)
    if output_format == "txt":
        if add_timestamps:
            return "_transcript_timestamped.txt", format_text_with_timestamps(
                segments, timestamp_interval
            )
        return "_transcript.txt", plain_text
    if output_format == "srt":
        return "_transcript.srt", format_as_srt(segments)
    if output_format == "vtt":
        return "_transcript.vtt", format_as_vtt(segments)
    result = {
        "text": plain_text,
        "segments": [
            {"id": i, "start": seg.start, "end": seg.end, "text": seg.text}
            for i, seg in enumerate(segments)
        ],
        "language": language,
        "model": model,
    }
    return "_transcript.json", json.dumps(result, ensure_ascii=False, indent=2)


def cohere_speaker_words(
    transcriber,
    audio,
    exclusive,
    language: str,
    speaker_names: dict[str, str],
    bridge: bool = False,
) -> list[diarization.Word]:
    """Transcribe each diarized speaker turn separately with Cohere.

    Speakers and turn times come straight from diarization; word times inside a
    turn are spread estimates (see cohere_engine). A turn of at most a second
    is flagged for checking unless it is a plain "Mhm" or "Ja": such turns are
    where the model invents words or diarization cut a sentence.

    With ``bridge``, a short turn inside another speaker's talk no longer
    splits that talk (see ``cohere_engine.bridge_interjections``).
    """
    from cohere_engine import (
        INTERJECTION_SECONDS, Span, Suspect, bridge_interjections, is_backchannel,
        place_interjections, speaker_spans,
    )

    spans = speaker_spans(exclusive)
    spans = bridge_interjections(spans) if bridge else [Span(*span) for span in spans]
    timed = []
    for index, span in enumerate(spans, start=1):
        kind = "interjection" if span.interjection else "turn"
        print(f"Transcribing {kind} {index}/{len(spans)} ({span.speaker})...", flush=True)
        span_words = transcriber.transcribe_span(audio, span.start, span.end, language, span.mute)
        text = " ".join(word for word, _, _ in span_words)
        short = span.interjection or span.end - span.start <= INTERJECTION_SECONDS
        if short and text and not is_backchannel(text):
            transcriber.suspects.append(
                Suspect(span.start, span.end, "very short turn; words may be cut or invented", text)
            )
        timed.append(span_words)

    words: list[diarization.Word] = []

    def add(word, span):
        text, start, end = word
        words.append(diarization.Word(
            len(words), text, start, end, span.speaker, speaker_names.get(span.speaker)
        ))

    # Each interjection follows the span it sits in (see bridge_interjections)
    index = 0
    while index < len(spans):
        host = index
        index += 1
        inner = []
        while index < len(spans) and spans[index].interjection:
            inner.append(index)
            index += 1
        placed = place_interjections(timed[host], [timed[i] for i in inner])
        for source, word in placed:
            add(word, spans[host] if source < 0 else spans[inner[source]])
    return words


def suspect_warnings(suspects) -> list[str]:
    """One "listen here" line per stretch the Cohere engine found implausible."""
    return [
        f"check {format_timestamp(s.start)[:8]}-{format_timestamp(s.end)[:8]}: {s.reason}"
        for s in suspects
    ]


def render_speaker_output(
    labelled: list[diarization.Word],
    exclusive,
    regular,
    output_format: str,
    metadata: dict,
) -> tuple[str, str, list[str]]:
    """Group speaker-labelled words into turns and render. Returns (suffix, content, warnings)."""
    turns = diarization.merge_turns(labelled)
    warnings = []
    unassigned = sum(word.speaker == "UNKNOWN" for word in labelled)
    if unassigned:
        warnings.append(f"{unassigned} words could not be assigned to a speaker")
    inferred = sum(word.inferred_speaker for word in labelled)
    if inferred:
        print(f"  {inferred} words outside any speaker turn took a neighbour's speaker")
    speakers = sorted({word.speaker for word in labelled} - {"UNKNOWN"})
    print(f"✓ {len(speakers)} speakers, {len(turns)} turns")

    if output_format == "txt":
        return "_transcript.txt", diarization.render_txt(turns), warnings
    if output_format == "srt":
        return "_transcript.srt", diarization.render_srt(turns, labelled), warnings
    if output_format == "vtt":
        return "_transcript.vtt", diarization.render_vtt(turns, labelled), warnings
    content = diarization.render_json(metadata, labelled, turns, exclusive, regular)
    return "_transcript.json", content, warnings


def parse_speakers(value: str) -> int | str:
    """``--speakers`` takes a speaker count or ``auto``."""
    if value.lower() == "auto":
        return "auto"
    try:
        count = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a number of speakers or 'auto'")
    if count < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Transcribe audio/video files with Whisper. The default engine (hf) uses "
            "the Swiss German fine-tune and writes Standard German; use --engine cpp "
            "for whisper.cpp with the stock OpenAI models. Add --speakers N to label "
            "who is speaking."
        )
    )
    parser.add_argument("input_file", nargs="?", help="Audio/video file supported by FFmpeg")
    parser.add_argument(
        "-e", "--engine",
        default="hf",
        choices=["hf", "cpp", "cohere", "cohere2", "granite"],
        help=(
            "hf: Hugging Face Whisper checkpoint (default); cpp: whisper.cpp; "
            "cohere: Cohere Transcribe Swiss German fine-tune (word times are "
            "estimates within each turn/chunk); cohere2: Cohere Transcribe 2.0, base "
            "model, verbatim, word times from its aligner (needs transformers with "
            "cohere_asr_v2; use with --speakers); granite: Granite Speech Plus via "
            "MLX (Apple Silicon only)"
        ),
    )
    parser.add_argument(
        "-m", "--model",
        help=(
            f"hf: Hugging Face model ID (default: {HF_DEFAULT_MODEL}); "
            f"cpp: one of {', '.join(CPP_MODELS)} (default: {CPP_DEFAULT_MODEL})"
        ),
    )
    parser.add_argument(
        "-l", "--language",
        default="de",
        help=(
            "Whisper language code/name (e.g. de, en, es, french) or "
            "auto/none for auto-detect (default: de)"
        ),
    )
    parser.add_argument(
        "--list-languages",
        action="store_true",
        help="List supported transcription languages and exit",
    )
    parser.add_argument(
        "-f", "--format",
        default="txt",
        choices=["txt", "srt", "vtt", "json"],
        help="Output format (default: txt)",
    )
    parser.add_argument(
        "-t", "--timestamps",
        action="store_true",
        help="Add periodic timestamps to text output (only for txt format)",
    )
    parser.add_argument(
        "--timestamp-interval",
        type=int,
        default=30,
        help="Interval in seconds for timestamps (default: 30)",
    )
    parser.add_argument(
        "-d", "--device", "-g", "--gpu",
        dest="device",
        default="auto",
        choices=["auto", "cpu", "cuda", "mps", "metal", "xpu"],
        help="Compute device (default: auto). mps and metal are interchangeable.",
    )
    parser.add_argument(
        "-s", "--speakers",
        type=parse_speakers,
        metavar="N|auto",
        help=(
            "Label speakers by diarization: the number of speakers, or 'auto' to "
            "estimate it. The pyannote diarizer needs HF_TOKEN on first use."
        ),
    )
    parser.add_argument(
        "--diarizer",
        choices=sorted(diarization.DIARIZERS),
        help=(
            "Diarization model for --speakers: nemotron (NVIDIA Nemotron 3 Diarization "
            "through MLX on Apple Silicon or Transformers wherever "
            "nemotron3_diarization is available, at most 8 speakers) or pyannote "
            f"(Community-1). Default here: {diarization.DEFAULT_DIARIZER}"
        ),
    )
    parser.add_argument(
        "--bridge-interjections",
        action="store_true",
        help=(
            "cohere engine with --speakers, experimental: transcribe a speaker's talk "
            "in one piece across another speaker's short turn ('Mhm') instead of "
            "cutting it there"
        ),
    )
    parser.add_argument(
        "--speaker-name",
        action="append",
        default=[],
        metavar="SPEAKER_00=NAME",
        help="Display name for a speaker label (repeatable)",
    )
    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=30.0,
        help="hf engine: audio window length, at most 30 (default: 30)",
    )
    parser.add_argument("-o", "--output", help="Output file (default: next to the input)")
    return parser


def main():
    parser = build_parser()
    force_utf8()  # before argparse, which prints help and errors
    args = parser.parse_args()

    if args.list_languages:
        print_supported_languages()
        return
    if not args.input_file:
        parser.error("input_file is required unless --list-languages is used")

    input_path = Path(args.input_file)
    if not input_path.is_file():
        parser.error(f"input file not found: {input_path}")
    if args.chunk_seconds <= 0 or args.chunk_seconds > 30:
        parser.error("--chunk-seconds must be greater than 0 and no more than 30")
    try:
        language = normalize_language(args.language)
        speaker_names = diarization.parse_speaker_names(args.speaker_name)
    except ValueError as error:
        parser.error(str(error))
    diarize = args.speakers is not None
    num_speakers = None if args.speakers == "auto" else args.speakers
    if speaker_names and not diarize:
        parser.error("--speaker-name needs --speakers")
    if args.diarizer and not diarize:
        parser.error("--diarizer needs --speakers")
    args.diarizer = args.diarizer or diarization.DEFAULT_DIARIZER
    if args.diarizer == "nemotron" and not diarization.nemotron_available():
        parser.error(
            "--diarizer nemotron needs MLX (Apple Silicon) or transformers with "
            "nemotron3_diarization; run `uv sync` or use --diarizer pyannote"
        )
    if diarize and args.timestamps:
        print("Note: -t is ignored with --speakers; every turn carries its own timestamps.")

    if args.engine == "cpp":
        model = args.model or CPP_DEFAULT_MODEL
        if model not in CPP_MODELS:
            parser.error(f"--engine cpp needs one of: {', '.join(CPP_MODELS)}")
    elif args.engine in COHERE_ENGINES:
        from cohere_engine import COHERE2_MODEL, COHERE_MODEL

        if language is None:
            parser.error(f"--engine {args.engine} needs -l (e.g. -l de)")
        if args.engine == "cohere2" and not capabilities.can_run_cohere2():
            hint = (
                "uv sync --extra cuda" if sys.platform == "win32" else "uv sync"
            )
            parser.error(
                "--engine cohere2 needs transformers with cohere_asr_v2 and "
                f"torchaudio; run `{hint}` or use -e cohere"
            )
        model = args.model or (COHERE2_MODEL if args.engine == "cohere2" else COHERE_MODEL)
        if args.engine == "cohere2" and not diarize:
            print(
                "Note: without --speakers, cohere2 may transcribe only one voice where "
                "a chunk holds two (mds/OPEN_POINTS.md, section I)."
            )
    elif args.engine == "granite":
        from granite_engine import GRANITE_MODEL

        if not check_metal_gpu():
            parser.error("--engine granite needs Apple Silicon (mlx-audio)")
        model = args.model or GRANITE_MODEL
    else:
        model = args.model or HF_DEFAULT_MODEL

    print(f"Transcribing: {input_path}")
    print(f"Engine: {args.engine} | Model: {model} | Language: {language or 'auto-detect'}")
    started = time.perf_counter()
    warnings: list[str] = []
    suspects: list = []  # stretches to check against the audio; Cohere only so far
    try:
        audio = decode_audio(input_path)
        if diarize:
            exclusive, regular = diarization.run_diarization(
                audio, num_speakers, diarization.choose_diarization_device(args.device),
                args.diarizer,
            )

        if args.engine in COHERE_ENGINES:
            from cohere_engine import Cohere2Transcriber, CohereTranscriber
            from hf_transcribe import select_device

            device, dtype = select_device("mps" if args.device == "metal" else args.device)
            if args.engine == "cohere2" and device == "mps":
                import torch

                dtype = torch.bfloat16  # the checkpoint's own; fp16 untried for 2.0 on MPS
            print(f"Loading {model} on {device} ({dtype})...")
            cls = Cohere2Transcriber if args.engine == "cohere2" else CohereTranscriber
            transcriber = cls(model, device, dtype)
            if diarize:
                labelled = cohere_speaker_words(
                    transcriber, audio, exclusive, language, speaker_names,
                    bridge=args.bridge_interjections,
                )
            else:
                timed = transcriber.transcribe_span(audio, 0.0, len(audio) / SAMPLE_RATE, language)
        elif args.engine == "cpp":
            timed = transcribe_cpp(audio, model, language, args.device, word_level=diarize)
        elif args.engine == "granite":
            from granite_engine import granite_words

            timed = granite_words(audio, model)
        else:
            timed = transcribe_hf(
                audio, model, language, args.device, args.chunk_seconds
            )

        if diarize:
            if args.engine not in COHERE_ENGINES:
                labelled = diarization.assign_speakers(
                    diarization.words_from_tuples(timed), exclusive, regular, speaker_names
                )
            metadata = {
                "input_file": input_path.name,
                "duration_seconds": len(audio) / SAMPLE_RATE,
                "engine": args.engine,
                "model": model,
                "language": language,
                "word_times": (
                    "spread within each diarized turn" if args.engine == "cohere"
                    else "aligned"  # cohere2: its own alignment heads
                ),
                "diarization_model": diarization.DIARIZERS[args.diarizer],
                "num_speakers": num_speakers,
                "speaker_names": speaker_names,
            }
            if args.engine in COHERE_ENGINES:
                metadata["suspect_spans"] = [asdict(s) for s in transcriber.suspects]
            suffix, content, warnings = render_speaker_output(
                labelled, exclusive, regular, args.format, metadata
            )
            count = f"{len(labelled)} words"
        else:
            if args.engine == "cpp":
                segments = [Segment(start, end, text) for text, start, end in timed]
            else:
                segments = words_to_segments(timed)
            suffix, content = render_output(
                segments, args.format, args.timestamps, args.timestamp_interval,
                language, model,
            )
            count = f"{len(segments)} segments"
        if args.engine in COHERE_ENGINES:
            suspects = transcriber.suspects
            warnings.extend(suspect_warnings(suspects))
    except (RuntimeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    elapsed = time.perf_counter() - started

    output_path = Path(args.output) if args.output else output_path_for(input_path, suffix)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")
    # Sidecar for transcript_to_docx.py. Rewritten when one is already there,
    # so a clean rerun does not leave old marks behind.
    suspects_path = output_path.with_suffix(".suspects.json")
    if suspects or suspects_path.exists():
        suspects_path.write_text(
            json.dumps({"suspects": [asdict(s) for s in suspects]}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    duration = len(audio) / SAMPLE_RATE
    speed = f" ({duration / elapsed:.1f}x real-time)" if elapsed > 0 else ""
    print(f"\n✓ {count} in {elapsed:.1f} s{speed}")
    print(f"✓ Saved to: {output_path}")
    for warning in warnings:
        print(f"Warning: {warning}")


if __name__ == "__main__":
    main()
