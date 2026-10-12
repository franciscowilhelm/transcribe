# Whisper Video Transcription

High-performance audio/video transcription using Whisper, with GPU acceleration on
Apple Silicon (Metal), NVIDIA (CUDA), and Intel Xe iGPUs (XPU).

> **Branch note — `intel-igpu`.** This branch ports the pipeline from the original
> Apple M4 / Metal setup to a Windows box with an Intel Core Ultra 7 255U (Xe-LPG
> iGPU). Intel GPU support currently reaches `hf_transcribe.py` and
> `fidelity_check.py` only; `transcribe.py`, `diarized_transcribe.py`,
> `benchmark_swissdial.py`, and `translate.py` still fall back to CPU on Windows.
> Open questions, measurements, and decisions are tracked in
> [mds/OPEN_POINTS.md](mds/OPEN_POINTS.md).

## Quick Start

```bash
# 1. Transcribe video with timestamps
uv run transcribe.py video.mp4 -m large-v3 -l de -t

# 2. Format with sentence breaks (optional)
uv run format_transcript.py video_transcript_timestamped.txt

# Done! You now have a formatted transcript with timestamps.
```

## Scripts

| Script | Purpose | GPU backends |
|---|---|---|
| `transcribe.py` | General transcription via whisper.cpp | Metal, CUDA, CPU |
| `hf_transcribe.py` | Swiss German / Hugging Face Whisper checkpoints | Metal (MPS), CUDA, **XPU**, CPU |
| `diarized_transcribe.py` | Two-speaker transcription with pyannote | Metal (MPS), CUDA, CPU |
| `translate.py` | NLLB translation of text and SRT files | Metal (MPS), CPU |
| `fidelity_check.py` | Backend/precision comparison harness | CPU, **XPU** |
| `benchmark_swissdial.py` | Swiss German model WER benchmark | Metal (MPS), CUDA |
| `format_transcript.py` | spaCy sentence segmentation of transcripts | — |
| `extract_pptx.py` | Pull text out of PowerPoint decks | — |
| `xpu_runtime.py` | Persistent Intel GPU kernel cache (imported, not run) | — |

## Features

- **GPU Acceleration** - Metal (Apple Silicon M1/M2/M3/M4), CUDA (NVIDIA), or XPU (Intel Xe iGPU)
- **Auto-detection** - Automatically detects and uses available GPU
- **Fast Processing** - ~10.8x real-time (10 min audio in ~55 s on M4 Pro); ~5.3x real-time on the Xe-LPG iGPU
- **Persistent Intel kernel cache** - Removes the ~25 min one-off SYCL compilation cost on Intel GPUs
- **Progress Tracking** - Real-time progress updates during transcription
- **Device Diagnostics** - GPU detection and device information
- **Multi-format Output** - TXT, SRT, VTT, JSON
- **Multi-language Transcription** - German (default), English, and all languages exposed by whisper.cpp
- **Swiss German fine-tunes** - Hugging Face checkpoints for dialect-to-Standard-German normalization
- **NLLB Translation** - Translate text and SRT subtitles with cue-preserving output
- **Periodic Timestamps** - Add timestamps at regular intervals (e.g., every 30 seconds)
- **Intelligent Formatting** - Automatic sentence segmentation using NLP
- **Fidelity harness** - Compare devices and dtypes against a CPU fp32 reference

## Prerequisites

- **Python 3.13** — pinned to `>=3.13,<3.14`. torch+xpu has no 3.14-compatible
  `triton-xpu` on Windows, so 3.14 is not usable here.
- **uv** package manager
- **ffmpeg** (for audio/video processing)
- **Accelerator** (optional but strongly recommended):
  - Apple Silicon Mac (M1 or newer) for Metal/MPS, **or**
  - NVIDIA GPU with CUDA installed, **or**
  - Intel Arc / Xe iGPU with a current Intel graphics driver for XPU

Dependency resolution is restricted to macOS and Windows (`[tool.uv] environments`
in `pyproject.toml`). Linux is not currently solvable with this lock file.

## Installation

```bash
# Install uv if not already installed
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```bash
# Install ffmpeg (macOS)
brew install ffmpeg
```

```bash
# Install ffmpeg (Windows)
winget install Gyan.FFmpeg
```

```bash
# Sync project dependencies
uv sync
```

`uv sync` handles the platform split automatically:

- **macOS** pulls `mlx-audio` (Apple-silicon only) and the standard PyPI torch.
- **Windows** pulls torch and torchaudio from Intel's `https://download.pytorch.org/whl/xpu`
  index (PyPI torch on Windows is CPU-only), plus `openvino`, `openvino-genai`,
  and `optimum-intel`.

For NVIDIA GPU support, install the CUDA Toolkit from
<https://developer.nvidia.com/cuda-downloads>.

The German spaCy model is a project dependency (`de-core-news-sm`) and installs
with `uv sync`. For English formatting, add its model as well:

```bash
uv add https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

The first run downloads the selected Whisper model (~3 GB for large-v3). The first
translation run downloads the selected NLLB model.

Verify an Intel GPU is visible to torch:

```bash
uv run python -c "import torch; print(torch.xpu.is_available())"
```

### Tests

```bash
uv run pytest
```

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

`transcribe.py` runs on whisper.cpp and offers Metal, CUDA, or CPU:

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

**There is no Intel GPU path in whisper.cpp here** — on the Intel box `transcribe.py`
runs on CPU. Use `hf_transcribe.py` with `--device xpu` for iGPU-accelerated work.

## Intel Xe iGPU (XPU) support

Intel GPU acceleration goes through PyTorch's XPU backend, which is wired into
`hf_transcribe.py` and `fidelity_check.py`.

```bash
# Auto-detect (CUDA > XPU > MPS > CPU)
uv run hf_transcribe.py interview.wav
```

```bash
# Force the Intel GPU
uv run hf_transcribe.py interview.wav --device xpu
```

Three branch-specific behaviours are worth knowing about.

**fp32 is the default on XPU**, unlike CUDA and MPS which default to fp16. Xe-LPG
has no bf16 support and no XMX matrix units, so fp16 buys no matmul throughput. It
measured *slower* than fp32 (7.07 s vs 5.66 s per 30 s window) and is the only
configuration carrying a precision risk against a bf16 checkpoint.

**Kernel compilation is cached persistently.** The first XPU inference compiles
SYCL/oneDNN kernels from scratch — measured at 1524 s for fp32 before the first
transcript appeared. `xpu_runtime.py` sets `SYCL_CACHE_PERSISTENT`/`SYCL_CACHE_DIR`
and Intel's `NEO_CACHE_*` variables before torch loads, moving that cost from
once-per-process to once-per-machine (1112 s → 12 s on the second run, for ~1.2 GB
on disk).

```bash
# Cache location (default: ~/.cache/intel-gpu-kernels)
export TRANSCRIBE_GPU_CACHE_DIR=/path/to/cache
```

`xpu_runtime.py` **must be imported before `torch`** — the SYCL runtime and Level
Zero driver read those variables at initialisation. Any new entry point needs:

```python
import xpu_runtime  # noqa: F401  - must precede torch
import torch
```

**Model loading stages through the checkpoint dtype.** `load_speech_model()` loads
the weights in their native precision and widens on the device, rather than asking
`from_pretrained` for fp32 directly — which would hold a full-width CPU copy and the
device copy live at once. Peak process memory for whisper-large-v3: 12.48 GB →
7.21 GB. The result is bit-identical, since bf16 widens to fp32 exactly.
(`device_map="xpu"` — the idiomatic alternative — fails on this iGPU, where a single
5.75 GiB allocation exceeds the Level Zero per-allocation limit despite 16 GiB free.)

## Swiss German fine-tuned models

For Swiss German speech with Standard German output:

```bash
uv run hf_transcribe.py input.wav
```

The default checkpoint is `Flurin17/whisper-large-v3-turbo-swiss-german`. The
fidelity work on this branch targets `Flix-AI/flix-swissgerman-full`, a full
whisper-large-v3 fine-tune published in bf16:

```bash
uv run hf_transcribe.py input.wav --model Flix-AI/flix-swissgerman-full
```

The first run downloads the model weights. The backend automatically uses CUDA,
Intel XPU, Apple Metal (MPS), or CPU, and accepts any audio/video format supported
by FFmpeg. It is separate from `transcribe.py` because Hugging Face Safetensors
weights cannot be loaded by whisper.cpp.

Useful options:

```bash
uv run hf_transcribe.py input.wav --device xpu
uv run hf_transcribe.py input.wav --device mps
uv run hf_transcribe.py input.wav -o transcript_swiss_model.txt
uv run hf_transcribe.py input.wav --chunk-seconds 30
```

The Flurin17 model is licensed CC BY-NC 4.0. Both fine-tunes are intended to
normalize Swiss German speech into Standard German rather than preserve dialect
spelling.

**Known limitation:** audio is sliced into hard 30 s windows with no overlap or
stride, so roughly half the cuts land mid-word. Over a 1 h interview that is ~120
boundaries and an estimated ~2 % WER floor — larger than any measured precision
effect. See section A1 of [mds/OPEN_POINTS.md](mds/OPEN_POINTS.md).

## Fidelity checking

`fidelity_check.py` compares transcription backends on identical audio using
**CPU fp32 as the reference**, and scores every other configuration by how far its
transcript drifts from it. That is far more sensitive than scoring against a short
ground-truth transcript.

```bash
# Compare cpu-fp32, xpu-fp32, and xpu-fp16 over a directory of clips
uv run fidelity_check.py tests/swiss-dial-samples --limit 12
```

```bash
# One configuration only
uv run fidelity_check.py clips/ --configs cpu-fp32 xpu-fp32
```

```bash
# Also score against ground-truth transcripts
uv run fidelity_check.py clips/ --reference-dir groundtruth/ --output benchmarks/fidelity.json
```

Each configuration runs in a **separate process** by default. PyTorch's CPU
allocator caches freed blocks rather than returning them to the OS, so several fp32
copies of a 1.55 B model in one process stack ~6 GB each and distort the timings of
whichever runs last. `--in-process` disables the isolation.

The report has three sections: speed (per padded 30 s window, plus the first-window
compilation cost), drift from `cpu-fp32`, and WER against ground truth when a
`--reference-dir` is given. Full results are written to `benchmarks/fidelity.json`.

Pilot results (12 SwissDial clips, `Flix-AI/flix-swissgerman-full`):

| config | steady/window | RTF | vs realtime | est. per 1 h | drift from cpu-fp32 |
|---|---|---|---|---|---|
| cpu-fp32 | 12.42 s | 0.414 | 2.4× | ~25 min | reference |
| xpu-fp32 | 5.66 s | 0.189 | 5.3× | ~11 min | 0 edits / 130 words, 12/12 identical |
| xpu-fp16 | 7.07 s | 0.236 | 4.2× | ~14 min | 0 edits / 130 words, 12/12 identical |

Treat the fidelity result as **provisional**: greedy decoding is discrete, the clips
are 2–6 s of read speech that never cross a 30 s boundary, and n = 12. Ground-truth
WER from this harness also needs a number/punctuation normalizer before it means
anything. See sections B1c and D of [mds/OPEN_POINTS.md](mds/OPEN_POINTS.md).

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
uv run diarized_transcribe.py interview.mp3 --language de --speaker-name SPEAKER_00=Anna --speaker-name SPEAKER_01=Ben
```

Each run writes `<name>_diarized.json`, `<name>_diarized.txt`, and
`<name>_diarized.srt` under `transcriptions/`. JSON is the canonical output and
retains every word timestamp, primary speaker, detected overlap, and alternate
active speaker.

On Apple Silicon, ASR and diarization use Metal/MPS. On an NVIDIA system, both
stages use CUDA. **On the Intel box this script has no XPU path yet and runs on
CPU** — `--device` accepts `auto`, `cpu`, `metal`, and `cuda` only. The Community-1
model runs locally after its first download. Use `--help` to see device, model,
output-directory, and speaker-count overrides.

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
```

```bash
# Force CPU instead of auto-selecting MPS on Apple Silicon
uv run translate.py "Arbeitsengagement ist ein zentrales Konstrukt" --device cpu
```

```bash
# Adjust subtitle line wrapping; use 0 to disable wrapping
uv run translate.py --input lecture_de.srt --output lecture_en.srt --srt-wrap-width 48
```

```bash
# Adjust how many subtitle cues or text lines are translated per model call
uv run translate.py --input lecture_de.srt --output lecture_en.srt --batch-size 2
```

`translate.py` supports `auto`, `mps`, and `cpu` only — there is no XPU or CUDA
branch, so it runs on CPU on the Intel box.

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

**Setup:** the German model ships as a project dependency and installs with
`uv sync`. For English:

```bash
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

**Apple M4 Pro — whisper.cpp / Metal, large-v3:**
- 10-minute audio: ~55 seconds (~10.8x real-time)
- 60-minute audio: ~5-6 minutes
- Model memory: ~3GB on GPU

**Intel Core Ultra 7 255U, Xe-LPG iGPU — `hf_transcribe.py`, whisper-large-v3 fine-tune:**
- `xpu-fp32`: 5.66 s per padded 30 s window (~5.3x real-time, ~11 min per hour of audio)
- `cpu-fp32`: 12.42 s per window (~2.4x real-time, ~25 min per hour)
- Peak process memory: ~7.2 GB at fp32 with staged loading
- A cold kernel cache adds ~18 min of one-off compilation on the first window; ~12 s once warm

Short clips make raw real-time factors look worse than they are: Whisper pads every
input to a full 30 s window, so per-window cost is the comparable figure.

## Supported File Formats

All audio/video formats supported by ffmpeg:
- **Video:** .mp4, .avi, .mov, .mkv, .webm, .flv
- **Audio:** .mp3, .wav, .m4a, .flac, .ogg, .aac

## Example Workflows

### Basic Transcription

```bash
uv run transcribe.py "./lectures/introduction.mp4" -m large-v3 -l de -f txt
```

Output: `introduction_transcript.txt`. Processing time for a 60-minute lecture:
~5-6 minutes on M4 Pro.

### Complete Pipeline with Timestamps and Formatting

```bash
# Step 1: Transcribe with timestamps every 30 seconds
uv run transcribe.py "./lecture.mp4" -m large-v3 -l de -f txt -t
```

```bash
# Step 2: Format with line breaks after each sentence
uv run format_transcript.py lecture_transcript_timestamped.txt
```

Result: `lecture_transcript_timestamped_formatted.txt`, with timestamps every 30 s
and one sentence per line.

### Swiss German interview on the Intel iGPU

```bash
# Warm the kernel cache once with a short clip
uv run hf_transcribe.py sample.wav --device xpu --model Flix-AI/flix-swissgerman-full
```

```bash
# Then run the real audio
uv run hf_transcribe.py interview.wav --device xpu --model Flix-AI/flix-swissgerman-full -o interview.txt
```

### Quick Processing for Long Videos

```bash
uv run transcribe.py "./3hour_lecture.mp4" -m medium -l de -f txt -t --timestamp-interval 60
```

Processing time: ~15-20 minutes on M4 Pro, versus ~30-35 min with large-v3.

## Device Diagnostics

`transcribe.py` displays GPU information on startup:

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

`hf_transcribe.py` and `fidelity_check.py` print the selected device and dtype
instead, e.g. `Loading Flix-AI/flix-swissgerman-full on xpu (torch.float32)...`.

## Monitor GPU Usage

- **macOS:** `sudo powermetrics --samplers gpu_power -i 1000`, or Activity Monitor → `Window > GPU History`
- **Windows / Intel:** Task Manager → Performance → GPU, or `xpu-smi` if installed
- **NVIDIA:** `nvidia-smi -l 1`

## Troubleshooting

**ffmpeg not found:**
```bash
brew install ffmpeg
```
```bash
winget install Gyan.FFmpeg
```

**Model download fails:**
- Check internet connection
- Ensure sufficient disk space (~3GB for large-v3)
- whisper.cpp models are cached in `~/Library/Application Support/pywhispercpp/models/`
  (macOS) or `%LOCALAPPDATA%\pywhispercpp\pywhispercpp\models` (Windows)
- Hugging Face checkpoints go to the shared HF cache (`~/.cache/huggingface`, or
  `%USERPROFILE%\.cache\huggingface`)

**Slow performance:**
- Verify the GPU is detected in device diagnostics
- Use a smaller model (medium, small) for faster processing
- Close other GPU-intensive applications

**First XPU run takes 20+ minutes before any output:**
- This is one-off SYCL/oneDNN kernel compilation, not a hang. It is cached; the
  second run reaches the first transcript in ~12 s.
- If it happens on *every* run, the entry point is importing `torch` without
  importing `xpu_runtime` first, so the cache variables are never applied.
- Check the cache is growing — `~/.cache/intel-gpu-kernels` should reach ~1.2 GB.

**XPU not detected:**
```bash
uv run python -c "import torch; print(torch.__version__, torch.xpu.is_available())"
```
- The version should carry an `+xpu` suffix on Windows; if not, torch came from
  PyPI instead of Intel's index — re-run `uv sync`
- Update the Intel graphics driver
- Fall back with `--device cpu`

**XPU out of memory during load:**
- Loading is already staged through the checkpoint dtype to halve peak memory
- Avoid `device_map`; it triggers a single oversized allocation that Level Zero rejects
- Use `--device cpu` for the reference run

**CUDA not detected on NVIDIA system:**
- Ensure CUDA Toolkit is installed: https://developer.nvidia.com/cuda-downloads
- Verify `nvidia-smi` works in terminal: `nvidia-smi`
- Force CUDA usage: `uv run transcribe.py video.mp4 -g cuda`
- If it still fails, fall back to CPU: `uv run transcribe.py video.mp4 -g cpu`

**Import errors:**
```bash
uv sync
```

**format_transcript.py errors:**
```bash
uv add https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

## Technical Details

- **Backends:**
  - whisper.cpp via pywhispercpp (`transcribe.py`) — GGML models, Metal/CUDA
  - Hugging Face Transformers (`hf_transcribe.py`, `diarized_transcribe.py`,
    `fidelity_check.py`) — Safetensors models, MPS/CUDA/XPU
- **GPU frameworks:**
  - Metal Performance Shaders (MPS) for Apple Silicon
  - CUDA for NVIDIA GPUs
  - SYCL / Level Zero via `torch.xpu` for Intel Xe iGPUs
- **Audio processing:** ffmpeg
- **Diarization:** pyannote speaker-diarization-community-1, run locally
- **Translation:** Hugging Face Transformers with direct NLLB seq2seq generation
- **NLP processing:** spaCy with language-specific models
- **GPU detection:** `nvidia-smi` for CUDA, `torch.xpu.is_available()` for Intel,
  system architecture check for Metal
- **Known platform split:** the lock file resolves transformers 5.5.4 on Windows
  (`optimum-intel` pins `<5.6`) and 5.14.1 on macOS. Generation behaviour can differ
  between minor versions, so keep fidelity comparisons within one platform until
  this is unified — see section B3 of [mds/OPEN_POINTS.md](mds/OPEN_POINTS.md).
