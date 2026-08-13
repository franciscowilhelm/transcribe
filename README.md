# Whisper Video Transcription

High-performance audio/video transcription using Whisper.cpp with GPU acceleration (Metal for Apple Silicon, CUDA for NVIDIA).

## Quick Start

```bash
# 1. Transcribe video with timestamps
uv run transcribe.py video.mp4 -m large-v3 -l de -t

# 2. Format with sentence breaks (optional)
uv run format_transcript.py video_transcript_timestamped.txt

# Done! You now have a formatted transcript with timestamps.
```

## Features

- **GPU Acceleration** - Metal (Apple Silicon M1/M2/M3/M4) or CUDA (NVIDIA)
- **Auto-detection** - Automatically detects and uses available GPU
- **Fast Processing** - ~10.8x real-time speed (10 min audio in ~55 seconds on M4 Pro)
- **Progress Tracking** - Real-time progress updates during transcription
- **Device Diagnostics** - GPU detection and device information
- **Multi-format Output** - TXT, SRT, VTT, JSON
- **Multi-language Transcription** - German (default), English, and all languages exposed by whisper.cpp
- **NLLB Translation** - Translate text and SRT subtitles with cue-preserving output
- **Periodic Timestamps** - Add timestamps at regular intervals (e.g., every 30 seconds)
- **Intelligent Formatting** - Automatic sentence segmentation using NLP

## Prerequisites

- **GPU Support:**
  - Apple Silicon Mac (M1 or newer) for Metal acceleration, OR
  - Linux/Windows with NVIDIA GPU and CUDA installed for CUDA acceleration
- Python 3.13+
- uv package manager
- ffmpeg (for audio/video processing)

## Installation

1. Install dependencies:
```bash
# Install uv if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install ffmpeg
# macOS:
brew install ffmpeg
# Ubuntu/Debian:
# sudo apt-get install ffmpeg

# For NVIDIA GPU support, install CUDA:
# Visit: https://developer.nvidia.com/cuda-downloads

# Sync project dependencies
uv sync

# Optional: Install German spaCy model for format_transcript.py
uv add https://github.com/explosion/spacy-models/releases/download/de_core_news_sm-3.8.0/de_core_news_sm-3.8.0-py3-none-any.whl
```

The first run will automatically download the selected Whisper model (~3GB for large-v3). The first translation run will also download the selected NLLB model.

**Note:** The spaCy language model is only needed if you plan to use `format_transcript.py` for sentence formatting. Transcription supports many Whisper languages; sentence formatting currently supports German and English only.

## Usage

### Basic Transcription

German language (default), saves as .txt:
```bash
uv run transcribe.py your_video.mp4
```

### Model Selection

```bash
# Large-v3 (default) - Best accuracy, ~10.8x real-time on M4 Pro
uv run transcribe.py your_video.mp4 -m large-v3

# Medium - Faster, good accuracy
uv run transcribe.py your_video.mp4 -m medium

# Small - Very fast, decent accuracy
uv run transcribe.py your_video.mp4 -m small
```

### Output Formats

```bash
# Plain text (default)
uv run transcribe.py your_video.mp4 -f txt

# SRT subtitles with timestamps
uv run transcribe.py your_video.mp4 -f srt

# WebVTT subtitles
uv run transcribe.py your_video.mp4 -f vtt

# JSON with segments and metadata
uv run transcribe.py your_video.mp4 -f json
```

### Language Options

```bash
# German (default)
uv run transcribe.py your_video.mp4 -l de

# English
uv run transcribe.py your_video.mp4 -l en

# Spanish
uv run transcribe.py your_video.mp4 -l es

# French by name
uv run transcribe.py your_video.mp4 -l french

# Auto-detect language
uv run transcribe.py your_video.mp4 -l auto

# Show every transcription language supported by the local whisper.cpp backend
uv run transcribe.py --list-languages
```

`transcribe.py` accepts Whisper language codes such as `it`, `pt`, `ja`, `zh`, `yue`, and `ar`, plus common language names and aliases. `format_transcript.py` is separate and still depends on installed spaCy models, so keep using it for German or English formatting for now.

### Timestamps

Add periodic timestamps to text output for easier navigation:

```bash
# Add timestamps every 30 seconds (default)
uv run transcribe.py your_video.mp4 -t

# Custom interval (e.g., every 60 seconds)
uv run transcribe.py your_video.mp4 -t --timestamp-interval 60

# Combine with other options
uv run transcribe.py lecture.mp4 -m large-v3 -l de -f txt -t
```

Output example with timestamps:
```
[00:00]
Wie ist die Arbeit der Organisationspsychologie? Okay, grüßt miteinander...

[00:30]
Eine Art wie man sich vorstellen kann, was Arbeit eigentlich für eine Rolle spielt...

[01:00]
Und das ist schon so ein erster Hinweis darauf, dass bei Arbeiten geht es...
```

### GPU Selection

Choose which GPU to use (Metal, CUDA, or CPU):

```bash
# Auto-detect (default) - prefers NVIDIA CUDA > Metal > CPU
uv run transcribe.py your_video.mp4

# Force NVIDIA GPU (CUDA)
uv run transcribe.py your_video.mp4 -g cuda

# Force Apple Silicon (Metal)
uv run transcribe.py your_video.mp4 -g metal

# Force CPU-only (no GPU acceleration)
uv run transcribe.py your_video.mp4 -g cpu

# Combine with other options
uv run transcribe.py lecture.mp4 -m large-v3 -l de -g cuda
```

The script will display available GPUs and which device is being used during initialization.

## Swiss German fine-tuned model

For Swiss German speech with Standard German output, use the Hugging Face
fine-tune `Flurin17/whisper-large-v3-turbo-swiss-german`:

```bash
uv run hf_transcribe.py input.wav
```

The first run downloads the model weights. The backend automatically uses CUDA,
Apple Metal (MPS), or CPU, and accepts any audio/video format supported by
FFmpeg. It is separate from `transcribe.py` because Hugging Face Safetensors
weights cannot be loaded by whisper.cpp.

Useful options:

```bash
uv run hf_transcribe.py input.wav --device mps
uv run hf_transcribe.py input.wav -o transcript_swiss_model.txt
```

The model is licensed CC BY-NC 4.0 and is intended to normalize Swiss German
speech into Standard German rather than preserve dialect spelling.

## Two-speaker transcription

`diarized_transcribe.py` combines Whisper with the local pyannote Community-1
pipeline. It produces word timestamps, anonymous speaker assignments, overlap
metadata, readable text, JSON, and SRT subtitles.

Before the first run:

1. Accept the access conditions for
   [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1).
2. Create a read token at <https://huggingface.co/settings/tokens>.
3. Export it for the current shell. Never add the token to this repository.

```bash
export HF_TOKEN="hf_..."
```

Transcribe Swiss German into Standard German with two speakers:

```bash
uv run diarized_transcribe.py podcast.mp3 --language gsw
```

Transcribe Standard German with two speakers:

```bash
uv run diarized_transcribe.py interview.mp3 --language de
```

The default `auto` backend uses the Swiss German Hugging Face fine-tune for
`gsw` and whisper.cpp `large-v3` for `de`. Override it for comparisons with
`--backend cpp` or `--backend hf`. Add optional display names like this:

```bash
uv run diarized_transcribe.py interview.mp3 --language de \
  --speaker-name SPEAKER_00=Anna \
  --speaker-name SPEAKER_01=Ben
```

Each run writes `<name>_diarized.json`, `<name>_diarized.txt`, and
`<name>_diarized.srt` under `transcriptions/`. JSON is the canonical output and
retains every word timestamp, primary speaker, detected overlap, and alternate
active speaker.

On Apple Silicon, ASR and diarization use Metal/MPS. On an NVIDIA system, both
stages use CUDA. The Community-1 model runs locally after
its first download. Use `--help` to see device, model, output-directory, and
speaker-count overrides.

## Translation

Translate short text with Meta's NLLB model:

```bash
uv run translate.py "Arbeitsengagement ist ein zentrales Konstrukt"
```

Translate an SRT subtitle file while preserving cue numbers and timestamps:

```bash
uv run translate.py --input lecture_de.srt --output lecture_en.srt
```

Useful options:

```bash
# Explicit language codes (German to English is the default)
uv run translate.py --input lecture_de.srt --output lecture_en.srt --src-lang deu_Latn --tgt-lang eng_Latn

# Force CPU instead of auto-selecting MPS on Apple Silicon
uv run translate.py "Arbeitsengagement ist ein zentrales Konstrukt" --device cpu

# Adjust subtitle line wrapping; use 0 to disable wrapping
uv run translate.py --input lecture_de.srt --output lecture_en.srt --srt-wrap-width 48

# Adjust how many subtitle cues or text lines are translated per model call
uv run translate.py --input lecture_de.srt --output lecture_en.srt --batch-size 2
```

For `.srt` input, the translator keeps each cue boundary intact: it preserves the original cue index and timestamp line, joins forced source line breaks within the cue before translation, then wraps translated text for subtitles. It does not merge text across cue boundaries.

Default translation model: `facebook/nllb-200-distilled-1.3B`. The command uses NLLB directly through `AutoTokenizer` and `AutoModelForSeq2SeqLM.generate()` because Transformers v5 removed the legacy `pipeline("translation")` task. NLLB language codes look like `deu_Latn`, `eng_Latn`, `fra_Latn`, and `spa_Latn`. Check the model card for the full language list and license terms. The NLLB model is released under CC-BY-NC, so treat it as non-commercial unless your use case is clearly covered.

## Post-Processing: Format Transcript

After transcription, use `format_transcript.py` to add line breaks after each sentence using intelligent NLP-based sentence detection:

Formatting currently supports German (`de`) and English (`en`) because it relies on language-specific spaCy models. Other languages can still be transcribed; skip this formatting step for them for now.

```bash
# Format a transcript (adds line breaks after sentences)
uv run format_transcript.py your_transcript.txt

# Format a timestamped transcript (preserves timestamps)
uv run format_transcript.py your_transcript_timestamped.txt

# Format English transcript
uv run format_transcript.py transcript.txt -l en

# Remove timestamps from output
uv run format_transcript.py transcript.txt --no-timestamps
```

**Setup (first time only):**
```bash
# Install German NLP model
uv add https://github.com/explosion/spacy-models/releases/download/de_core_news_sm-3.8.0/de_core_news_sm-3.8.0-py3-none-any.whl

# Or English NLP model
uv add https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

**Before formatting:**
```
[00:00] Wie ist die Arbeit der Organisationspsychologie? Okay, grüßt miteinander. Wir fangen an. Herzlich willkommen zur Vorlesung...
```

**After formatting:**
```
[00:00]
Wie ist die Arbeit der Organisationspsychologie?
Okay, grüßt miteinander.
Wir fangen an.
Herzlich willkommen zur Vorlesung Arbeitsorganisationspsychologie Teil 2.
...
```

**Why use NLP instead of splitting on dots?**
- Handles abbreviations correctly (e.g., "Prof. Dr.")
- Respects decimal numbers (e.g., "3.14")
- Works with multi-sentence constructs
- Language-aware grammar rules

## Available Models

| Model | Parameters | Size | Speed | Accuracy | Recommended For |
|-------|-----------|------|-------|----------|-----------------|
| `tiny` | ~39M | ~75MB | Fastest | Basic | Quick tests |
| `base` | ~74M | ~142MB | Very fast | Good | Fast processing |
| `small` | ~244M | ~466MB | Fast | Better | Balanced use |
| `medium` | ~769M | ~1.5GB | Moderate | Great | Production |
| `large-v3` | ~1.54B | ~3GB | Good | Best | Multilingual, technical content (default) |
| `turbo` | ~809M | ~1.6GB | Fast | Excellent | Quick + accurate |

**Default:** `large-v3` (best for German with English technical terms)

## Performance

**Benchmarks on Apple M4 Pro:**
- 10-minute audio: ~55 seconds (~10.8x real-time)
- 60-minute audio: ~5-6 minutes
- Model memory: ~3GB on GPU (large-v3)
- GPU utilization: Uses Metal acceleration automatically

## Supported File Formats

All audio/video formats supported by ffmpeg:
- **Video:** .mp4, .avi, .mov, .mkv, .webm, .flv
- **Audio:** .mp3, .wav, .m4a, .flac, .ogg, .aac

## Example Workflows

### Basic Transcription

```bash
# Transcribe a 60-minute German lecture
uv run transcribe.py "./lectures/introduction.mp4" -m large-v3 -l de -f txt

# Output: introduction_transcript.txt
# Processing time: ~5-6 minutes on M4 Pro
```

### Complete Pipeline with Timestamps and Formatting

```bash
# Step 1: Transcribe with timestamps every 30 seconds
uv run transcribe.py "./lecture.mp4" -m large-v3 -l de -f txt -t

# Output: lecture_transcript_timestamped.txt
# Contains: timestamps every 30s + continuous text

# Step 2: Format with line breaks after each sentence
uv run format_transcript.py lecture_transcript_timestamped.txt

# Output: lecture_transcript_timestamped_formatted.txt
# Contains: timestamps + one sentence per line
```

### Quick Processing for Long Videos

```bash
# Use medium model for faster processing (still excellent quality)
uv run transcribe.py "./3hour_lecture.mp4" -m medium -l de -f txt -t --timestamp-interval 60
uv run format_transcript.py 3hour_lecture_transcript_timestamped.txt

# Processing time: ~15-20 minutes on M4 Pro (vs ~30-35 min with large-v3)
```

## Device Diagnostics

The script automatically displays GPU information on startup:

**On Apple Silicon:**
```
============================================================
Device Diagnostics
============================================================
Platform: Darwin arm64
Python: 3.13.0
✓ Metal GPU acceleration available (Apple Silicon)
✓ pywhispercpp installed

→ Using: Metal (Apple Silicon)
============================================================
```

**On Linux/Windows with NVIDIA:**
```
============================================================
Device Diagnostics
============================================================
Platform: Linux x86_64
Python: 3.13.0
✓ NVIDIA GPU(s) detected via CUDA:
  - NVIDIA RTX 4090
✓ pywhispercpp installed

→ Using: CUDA (NVIDIA GPU)
============================================================
```

During transcription, the script will show:
- Selected GPU device
- Model memory allocation
- Transcription speed and elapsed time

## Monitor GPU Usage

While transcribing, monitor GPU usage in another terminal:
```bash
sudo powermetrics --samplers gpu_power -i 1000
```

Or use Activity Monitor: `Window > GPU History`

## Troubleshooting

**ffmpeg not found:**
```bash
brew install ffmpeg
```

**Model download fails:**
- Check internet connection
- Ensure sufficient disk space (~3GB for large-v3)
- Models are cached in: `~/Library/Application Support/pywhispercpp/models/`

**Slow performance:**
- Verify GPU is detected in device diagnostics
- For Metal: Ensure it shows "✓ Metal GPU acceleration available"
- For CUDA: Ensure it shows "✓ NVIDIA GPU(s) detected"
- Use a smaller model (medium, small) for faster processing
- Close other GPU-intensive applications

**CUDA not detected on NVIDIA system:**
- Ensure CUDA Toolkit is installed: https://developer.nvidia.com/cuda-downloads
- Verify `nvidia-smi` works in terminal: `nvidia-smi`
- Force CUDA usage: `uv run transcribe.py video.mp4 -g cuda`
- If it still fails, fall back to CPU: `uv run transcribe.py video.mp4 -g cpu`

**GPU memory issues:**
- Try a smaller model (medium, small, base)
- Reduce other GPU workload
- Use `nvidia-smi` or Activity Monitor to check GPU utilization

**Import errors:**
```bash
uv sync  # Re-sync dependencies
```

**format_transcript.py errors:**
```bash
# If you get "Can't find model 'de_core_news_sm'" error:
uv add https://github.com/explosion/spacy-models/releases/download/de_core_news_sm-3.8.0/de_core_news_sm-3.8.0-py3-none-any.whl

# For English:
uv add https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

## Technical Details

- **Backend:** Whisper.cpp with GPU acceleration (Metal/CUDA)
- **Python bindings:** pywhispercpp
- **GPU frameworks:**
  - Metal Performance Shaders (MPS) for Apple Silicon
  - CUDA for NVIDIA GPUs
- **Audio processing:** ffmpeg
- **Model format:** GGML quantized models
- **Translation:** Hugging Face Transformers with direct NLLB seq2seq generation, using MPS on Apple Silicon when available
- **NLP processing:** spaCy with language-specific models
- **Sentence detection:** Statistical models trained on German/English corpora
- **GPU detection:** nvidia-smi for CUDA, system architecture check for Metal
