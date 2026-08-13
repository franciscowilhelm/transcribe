#!/usr/bin/env python3
"""
Video/Audio Transcription Script using Whisper.cpp
Defaults to German and supports Whisper languages with GPU acceleration (Metal/CUDA)
"""

from pywhispercpp.model import Model, pw
import argparse
import sys
from pathlib import Path
from tqdm import tqdm
import time
import platform
import subprocess
import os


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
            gpu_names = result.stdout.strip().split("\n")
            return True, gpu_names
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return False, []


def check_metal_gpu():
    """Check if Metal GPU is available (Apple Silicon)."""
    return platform.system() == "Darwin" and platform.machine() == "arm64"


def print_device_diagnostics(gpu_device: str = "auto"):
    """Print diagnostics about GPU/Metal availability and usage."""
    print("\n" + "="*60)
    print("Device Diagnostics")
    print("="*60)

    # System info
    print(f"Platform: {platform.system()} {platform.machine()}")
    print(f"Python: {platform.python_version()}")

    # Check available GPU options
    has_metal = check_metal_gpu()
    has_nvidia, nvidia_gpus = check_nvidia_gpu()

    if has_metal:
        print("✓ Metal GPU acceleration available (Apple Silicon)")
    if has_nvidia:
        print(f"✓ NVIDIA GPU(s) detected via CUDA:")
        for gpu in nvidia_gpus:
            print(f"  - {gpu}")

    if not has_metal and not has_nvidia:
        print("  No GPU acceleration detected (will use CPU)")

    # Show selected device
    if gpu_device == "auto":
        if has_nvidia:
            selected = "CUDA (NVIDIA GPU)"
        elif has_metal:
            selected = "Metal (Apple Silicon)"
        else:
            selected = "CPU"
    else:
        selected = gpu_device.upper()

    print(f"\n→ Using: {selected}")

    # Check PyWhisperCPP
    try:
        import pywhispercpp
        print(f"✓ pywhispercpp installed")
    except ImportError:
        print("✗ pywhispercpp not found")

    print("="*60 + "\n")


def transcribe_file(
    input_file: str,
    model_name: str = "large-v3",
    language: str = "de",
    output_format: str = "txt",
    add_timestamps: bool = False,
    timestamp_interval: int = 30,
    gpu_device: str = "auto"
):
    """
    Transcribe audio/video file to text.

    Args:
        input_file: Path to input audio/video file
        model_name: Whisper model to use (tiny, base, small, medium, large, large-v3, turbo)
        language: Whisper language code/name, or None for auto-detect
        output_format: Output format (txt, srt, vtt, json)
        add_timestamps: Add periodic timestamps to text output
        timestamp_interval: Interval in seconds for timestamps (default: 30)
        gpu_device: GPU device to use ('auto', 'cuda', 'metal', 'cpu')

    Note: GPU acceleration (CUDA for NVIDIA, Metal for Apple Silicon) when available
    """

    try:
        language = normalize_language(language)
    except ValueError as error:
        print(f"Error: {error}")
        sys.exit(1)

    input_path = Path(input_file)
    if not input_path.exists():
        print(f"Error: File '{input_file}' not found")
        sys.exit(1)

    # Show device diagnostics
    print_device_diagnostics(gpu_device)

    print(f"Loading Whisper model: {model_name}")
    print("Note: First run will download the model (this may take a while)")

    # Determine which GPU to use
    has_metal = check_metal_gpu()
    has_nvidia, _ = check_nvidia_gpu()

    if gpu_device.lower() == "auto":
        # Auto-select: prefer NVIDIA CUDA, then Metal, then CPU
        if has_nvidia:
            use_gpu = "cuda"
        elif has_metal:
            use_gpu = "metal"
        else:
            use_gpu = "cpu"
    else:
        use_gpu = gpu_device.lower()

    # Validate device selection
    if use_gpu == "cuda" and not has_nvidia:
        print("✗ CUDA requested but no NVIDIA GPU detected. Falling back to CPU.")
        use_gpu = "cpu"
    elif use_gpu == "metal" and not has_metal:
        print("✗ Metal requested but not on Apple Silicon. Falling back to CPU.")
        use_gpu = "cpu"

    # Set environment variables and model parameters based on device
    if use_gpu == "cuda":
        print("✓ Using CUDA (NVIDIA GPU) acceleration")
        os.environ["GGML_CUDA"] = "1"
        model = Model(
            model_name,
            n_threads=8
        )
    elif use_gpu == "metal":
        print("✓ Using Metal (Apple Silicon) acceleration")
        os.environ["GGML_METAL"] = "1"
        model = Model(
            model_name,
            n_threads=8
        )
    else:
        print("→ Using CPU (no GPU acceleration)")
        model = Model(
            model_name,
            n_threads=8
        )

    print(f"✓ Model loaded successfully")

    print(f"\nTranscribing: {input_file}")
    print(f"Language: {language if language else 'auto-detect'}")
    print("="*60)

    # Transcribe with progress tracking
    start_time = time.time()

    # pywhispercpp transcribe method with anti-loop fixes
    # Solution 1: Force chunking to prevent stuck loops (disabled n_processors to avoid GPU hangs)
    # Solution 2: Reduce context and add anti-loop decoding parameters
    segments = model.transcribe(
        str(input_path),
        language=language if language else None,
        n_threads=6,             # Reduced from 8 to lower GPU stress
        # n_processors=4,        # DISABLED: Causes GPU hangs on long files with Metal
        no_context=True,         # Don't carry text context forever
        n_max_text_ctx=64,       # Smaller context window (reduces repetition)
        temperature_inc=0.2,     # Helps escape repetition loops
        no_speech_thold=0.6,     # More conservative no-speech detection
        logprob_thold=-1.0,      # Log probability threshold
        entropy_thold=2.4,       # Entropy threshold for detection
    )

    elapsed_time = time.time() - start_time

    # Diagnostic: Check for wrapper bugs or decoder loops
    print("\n" + "="*60)
    print("Segment Diagnostics:")
    print(f"  Total segments: {len(segments)}")
    print(f"  Unique segment objects: {len({id(s) for s in segments})}")
    print(f"  Unique (t0,t1) pairs: {len({(s.t0,s.t1) for s in segments})}")
    if len(segments) >= 50:
        print(f"  Unique texts (last 50): {len({s.text.strip() for s in segments[-50:]})}")
    else:
        print(f"  Unique texts (all): {len({s.text.strip() for s in segments})}")
    print("="*60)

    # segments is a list of segment objects

    # Prepare output filename
    output_base = input_path.stem

    print(f"\n✓ Transcription completed in {elapsed_time:.1f} seconds")
    print(f"✓ Processed {len(segments)} segments")
    print("="*60)

    plain_text = " ".join([segment.text.strip() for segment in segments])

    # Save in requested format
    if output_format == "txt":
        if add_timestamps:
            # Build text with periodic timestamps
            full_text = format_text_with_timestamps(segments, timestamp_interval)
            output_file = f"{output_base}_transcript_timestamped.txt"
        else:
            # Build plain text
            full_text = plain_text
            output_file = f"{output_base}_transcript.txt"

        with open(output_file, "w", encoding="utf-8") as f:
            f.write(full_text)
        print(f"\n✓ Transcript saved to: {output_file}")

    elif output_format == "srt":
        output_file = f"{output_base}_transcript.srt"
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(format_as_srt(segments))
        print(f"\n✓ SRT subtitles saved to: {output_file}")

    elif output_format == "vtt":
        output_file = f"{output_base}_transcript.vtt"
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(format_as_vtt(segments))
        print(f"\n✓ VTT subtitles saved to: {output_file}")

    elif output_format == "json":
        import json
        output_file = f"{output_base}_transcript.json"
        result = {
            "text": plain_text,
            "segments": [
                {
                    "id": i,
                    "start": seg.t0,
                    "end": seg.t1,
                    "text": seg.text
                }
                for i, seg in enumerate(segments)
            ],
            "language": language
        }
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\n✓ JSON output saved to: {output_file}")

    return segments


def format_as_srt(segments):
    """Format segments as SRT subtitles."""
    srt_content = []
    for i, segment in enumerate(segments, start=1):
        # pywhispercpp uses centiseconds (10ms units), not milliseconds
        start = format_timestamp(segment.t0 / 100.0)
        end = format_timestamp(segment.t1 / 100.0)
        text = segment.text.strip()
        srt_content.append(f"{i}\n{start} --> {end}\n{text}\n")
    return "\n".join(srt_content)


def format_as_vtt(segments):
    """Format segments as WebVTT subtitles."""
    vtt_content = ["WEBVTT\n"]
    for segment in segments:
        # pywhispercpp uses centiseconds (10ms units), not milliseconds
        start = format_timestamp(segment.t0 / 100.0)
        end = format_timestamp(segment.t1 / 100.0)
        text = segment.text.strip()
        vtt_content.append(f"{start} --> {end}\n{text}\n")
    return "\n".join(vtt_content)


def format_timestamp(seconds):
    """Convert seconds to timestamp format (HH:MM:SS,mmm)."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int((seconds - int(seconds)) * 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_simple_timestamp(seconds):
    """Convert seconds to simple timestamp format [HH:MM:SS]."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    if hours > 0:
        return f"[{hours:02d}:{minutes:02d}:{secs:02d}]"
    else:
        return f"[{minutes:02d}:{secs:02d}]"


def format_text_with_timestamps(segments, interval_seconds=30):
    """
    Format segments as text with periodic timestamps.

    Args:
        segments: List of transcription segments
        interval_seconds: Add timestamp every N seconds (default: 30)

    Returns:
        Formatted text with timestamps
    """
    result = []
    next_timestamp_boundary = 0
    current_block = []

    for segment in segments:
        segment_start = segment.t0 / 100.0  # Convert centiseconds to seconds
        segment_text = segment.text.strip()

        # Check if we've passed one or more timestamp boundaries
        while segment_start >= next_timestamp_boundary:
            # Flush previous block if it has content
            if current_block:
                result.append(" ".join(current_block))
                result.append("\n\n")  # Add spacing between timestamp blocks
                current_block = []

            # Add timestamp marker
            result.append(f"{format_simple_timestamp(next_timestamp_boundary)}\n")

            # Move to next boundary
            next_timestamp_boundary += interval_seconds

        # Add segment text to current block
        current_block.append(segment_text)

    # Flush remaining text
    if current_block:
        result.append(" ".join(current_block))

    return "".join(result).strip()


def main():
    parser = argparse.ArgumentParser(
        description="Transcribe audio/video files using Whisper.cpp with GPU acceleration (CUDA/Metal)"
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        help="Path to audio/video file"
    )
    parser.add_argument(
        "-m", "--model",
        default="large-v3",
        choices=["tiny", "base", "small", "medium", "large", "large-v3", "turbo"],
        help="Whisper model to use (default: large-v3)"
    )
    parser.add_argument(
        "-l", "--language",
        default="de",
        help=(
            "Whisper language code/name (e.g. de, en, es, french) or "
            "auto/none for auto-detect (default: de)"
        )
    )
    parser.add_argument(
        "--list-languages",
        action="store_true",
        help="List transcription languages supported by whisper.cpp and exit"
    )
    parser.add_argument(
        "-f", "--format",
        default="txt",
        choices=["txt", "srt", "vtt", "json"],
        help="Output format (default: txt)"
    )
    parser.add_argument(
        "-t", "--timestamps",
        action="store_true",
        help="Add periodic timestamps to text output (only for txt format)"
    )
    parser.add_argument(
        "--timestamp-interval",
        type=int,
        default=30,
        help="Interval in seconds for timestamps (default: 30)"
    )
    parser.add_argument(
        "-g", "--gpu",
        default="auto",
        choices=["auto", "cuda", "metal", "cpu"],
        help="GPU device to use: auto (auto-detect), cuda (NVIDIA), metal (Apple Silicon), or cpu (default: auto)"
    )

    args = parser.parse_args()

    if args.list_languages:
        print_supported_languages()
        return

    if not args.input_file:
        parser.error("input_file is required unless --list-languages is used")

    transcribe_file(
        args.input_file,
        model_name=args.model,
        language=args.language,
        output_format=args.format,
        add_timestamps=args.timestamps,
        timestamp_interval=args.timestamp_interval,
        gpu_device=args.gpu
    )


if __name__ == "__main__":
    main()
