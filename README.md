# Interview Transcription

Local transcription of Swiss German interviews into Standard German text, with speaker
labels and name flags for de-identification. Everything runs on the machine the audio
is on; no audio or transcript leaves it.

The main setup has three parts:

1. **Transcription:** Cohere Transcribe 2.0 wherever the installed transformers
   carries `cohere_asr_v2` and torchaudio is installed (Apple Silicon, Linux/NVIDIA
   and Windows/NVIDIA), a Swiss German fine-tune of Cohere Transcribe 1 elsewhere.
2. **Speaker labels:** NVIDIA Nemotron 3 Diarization through MLX on Apple Silicon or
   Transformers wherever `nemotron3_diarization` is available, pyannote Community-1
   elsewhere.
3. **Name flags (PII check):** two GLiNER models and spaCy find names, and an optional
   local LLM drops flags that are not names.

Whisper (a Swiss German fine-tune, plus whisper.cpp for other languages) is still
included as the fallback and is what `transcribe.py` uses without `-e cohere`. It runs
on Apple Silicon (MPS/Metal), NVIDIA (CUDA) and Intel Xe iGPUs (XPU).

Open questions and decisions are tracked in [mds/OPEN_POINTS.md](mds/OPEN_POINTS.md).

## Main setup

`interview.py` runs this setup end to end; the sections further down give each step's
options and measurements.

### Transcription: Cohere Transcribe 2.0 (Mac and Linux/NVIDIA)

[`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
(`-e cohere2`) is the default on Apple Silicon, Linux/NVIDIA and Windows/NVIDIA. It is
the base model, with no Swiss German fine-tune yet, run in verbatim mode (fillers and repeated words kept) and one
speaker turn at a time. Spot-checked on three real interviews against transcripts
corrected from the Cohere 1 fine-tune, it was better overall; its errors cluster in
Swiss pronunciation that Standard German speakers would not use (such as *ch*). Word
times come from the model's own aligner instead of being estimated. Use it with
`--speakers`: on a stretch holding two voices it was seen to transcribe only one. It
needs transformers with `cohere_asr_v2`, which the 5.27 release carries on Linux and
Windows and the pinned git build on the Mac, plus torchaudio — on Windows that comes
with `uv sync --extra cuda`, so a plain `uv sync` there falls back to the Cohere 1
fine-tune below. The weights are a 4.3 GB download, Apache 2.0.
Details and measurements are in [mds/OPEN_POINTS.md](mds/OPEN_POINTS.md), section I;
`compare_transcripts.py` makes the spot-check report.

### Transcription: Cohere Transcribe 1, Swiss German fine-tune

[`Flurin17/cohere-transcribe-swiss-german`](https://huggingface.co/Flurin17/cohere-transcribe-swiss-german)
is a fine-tune of Cohere Transcribe that writes Swiss German speech as Standard German
text (`-e cohere`). It is not a Whisper model. With speaker labels, every speaker turn
is transcribed on its own, so turn boundaries come from the diarizer. Without them, the
audio is cut at the quietest point near every 35 s instead of in fixed 30 s windows.
Runaway decoding (repetition loops, implausibly dense text) is detected, listed at the
end of the run, and can be marked in the Word document. The weights are a 4.1 GB
download, licensed CC BY-NC 4.0 (non-commercial). See
[Notes on the Cohere engine](#notes-on-the-cohere-engine).

### Speaker labels: Nemotron 3 Diarization

On Apple Silicon, `--speakers` uses
[NVIDIA Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization)
through MLX (about 200 MB, no token needed). It diarizes an hour of audio in about 6 s.
In a blind listening test over three interviews it was right more than twice as often as
pyannote where the two disagreed, and it put half as many words under the wrong speaker.
On Linux/NVIDIA and Windows/NVIDIA the same checkpoint runs through Transformers on
CUDA, so Nemotron is the default there too. pyannote Community-1 stays as the
fallback (anywhere without MLX or transformers 5.27); it needs a free Hugging Face
token and took about 2.5 min per hour of audio on the same Mac. See
[Speaker labels](#speaker-labels).

### Name flags: GLiNER, spaCy and a local LLM check

`deid_flag.py` flags persons, places and organizations for a reviewer to anonymize. Two
GLiNER models and spaCy's German NER find candidates, and every name found is then
searched for in all transcripts of a batch. Detection alone catches every name in the
synthetic test interview, but only about 60 % of its flags are names. The optional LLM
check (`--llm`) asks a local model to drop flags that are not names, which brings this to
about 97 %. It talks only to a server on the same machine: Nemotron 3.5 Bolt E4B in
Unsloth Studio is the Mac default, and Ollama with Gemma 4 12B works anywhere. The Word
document highlights the remaining flags. See
[Flagging names for de-identification](#flagging-names-for-de-identification).

### System requirements

The figures for the name flags and for Nemotron were measured on an M4 Pro with 24 GB.
The memory and VRAM figures for Cohere are estimates from its 4.1 GB of weights, not
measurements; please report numbers from other machines.

| | Minimal | Recommended |
|---|---|---|
| **Mac** (full setup with Nemotron) | Apple Silicon (M1 or newer), 16 GB unified memory | M-series Pro or Max, 24 GB or more |
| **Linux** (full setup with Nemotron) | NVIDIA GPU with 8 GB VRAM, 16 GB RAM | NVIDIA GPU with 12 GB VRAM or more, 32 GB RAM |
| **Windows** (full setup with Nemotron) | NVIDIA GPU with 8 GB VRAM, 16 GB RAM | NVIDIA GPU with 12 GB VRAM or more, 32 GB RAM |
| **Free disk** | 20 GB | 40 GB |
| **LLM check** | none (skip `--llm`) | Nemotron 3.5 Bolt E4B (Mac) or another local model that fits next to the other steps |

- **16 GB** runs transcription, speaker labels and name detection (detection peaks at
  about 5 GB). The LLM check then needs a small model such as Nemotron 3.5 Bolt E4B and
  other large applications closed. Gemma 4 12B through Ollama grows to about 16 GB over a
  run and needs 24 GB.
- **Disk:** Cohere 4.1 GB, the two GLiNER models about 1.1 GB each, Nemotron 0.2 GB, the
  Whisper fallback 1.6 GB, a few GB for the LLM, and several GB for the Python
  environment (torch).
- **Without a GPU** everything also runs on the CPU, much more slowly. Intel Xe iGPUs
  run the Whisper fallback on XPU, and Nemotron should run there too (not yet tried
  on an Intel machine); pyannote stays on the CPU.
- **Software:** Python 3.13, uv and ffmpeg (see [Prerequisites](#prerequisites)). The
  lock file resolves on macOS, Linux and Windows.

### Defaults by platform

The wizard picks by installed capability, not by `sys.platform`: `cohere2` when
`transformers` carries `cohere_asr_v2`, and `nemotron` when MLX is installed (Mac)
or `transformers` carries `nemotron3_diarization`. Otherwise it falls back to
Cohere 1 and pyannote. The current lock resolves:

| Platform | Transcription | Speaker labels | Torch |
|---|---|---|---|
| Mac, Apple Silicon | `cohere2` | `nemotron` (MLX) | PyPI torch (MPS) |
| Linux, NVIDIA | `cohere2` | `nemotron` (Transformers/CUDA) | PyPI torch (CUDA 13.2), plain `uv sync` |
| Windows, NVIDIA | `cohere2` | `nemotron` (Transformers/CUDA) | `uv sync --extra cuda` (also brings torchaudio) |
| Windows, Intel iGPU | `cohere` | `nemotron` (Transformers/XPU; untested) | `uv sync --extra xpu` |
| CPU only | `cohere2` (`cohere` on Windows, no torchaudio) | `nemotron` on CPU | `uv sync` |

Linux and Windows resolve the transformers 5.27 release, the Mac a pinned 5.28
development build; all of them carry Cohere 2.0 and Nemotron. Cohere 2.0 also needs
torchaudio, which the Intel extra on Windows does not have. The capability check is
in `capabilities.py`; platform differences that remain are tracked in
[mds/OPEN_POINTS.md](mds/OPEN_POINTS.md), F2.

Every default can be overridden: `-e cohere2` or `-e cohere` in `transcribe.py`,
`--diarizer nemotron|pyannote`, and `-d auto|cuda|xpu|mps|cpu`.

## Quick Start

```bash
uv sync
```

On Windows, add the GPU build of torch: `uv sync --extra cuda` for NVIDIA or
`uv sync --extra xpu` for Intel (see [Installation](#installation)). The CUDA extra
also installs torchaudio, which Cohere 2.0's word times need and the Intel extra
does not have.

```bash
uv run transcribe.py interview.mp4
```

This writes `interview_transcript.txt` next to the input. Add `-f srt` for subtitles,
`-t` for a `[mm:ss]` marker every 30 seconds, or `--speakers 2` to label who speaks.

For interviews, the simplest route is the interactive wizard. It asks for the
files, which steps to run (transcription, de-identification flags, LLM check, Word
document), and, after showing each speaker's first lines, what to call them:

```bash
uv run interview.py
```

`--dry-run` asks everything and prints the commands without running them. Several
interviews can go through together, so a name found in one is flagged in all. The
wizard pauses before flagging, because flags must match the final `.txt`: correct
the transcript first, then run the wizard again on the `_transcript.txt` files.

The same steps by hand: Cohere 2.0 with speaker labels, then a Word document for
checking against the audio:

```bash
uv run transcribe.py interview.m4a -e cohere2 --speakers 2
```

```bash
uv run transcript_to_docx.py interview_transcript.txt --speaker-name SPEAKER_00=Interviewerin --speaker-name SPEAKER_01=Befragte
```

[docs/cheatsheet.html](docs/cheatsheet.html) is a one-page reference for this workflow
and the other options.

## Scripts

| Script | Purpose | GPU backends |
|---|---|---|
| `interview.py` | Interactive wizard: transcription, name flags and Word documents in one go | (as the scripts it runs) |
| `transcribe.py` | Transcription, optionally with speaker labels (`--speakers`) | MPS/Metal, CUDA, **XPU** (hf only), CPU |
| `translate.py` | NLLB translation of text and SRT files | CUDA, MPS, CPU |
| `format_transcript.py` | spaCy sentence segmentation of transcripts | — |
| `transcript_to_docx.py` | Speaker-labelled `.txt` transcript to a formatted Word document | — |
| `deid_flag.py` | Flag person, place and organization names for de-identification | CPU |
| `extract_speaker.py` | One speaker's turns from transcript Word documents, as a TSV table | — |
| `compare_setups.py` | Transcribe interviews with each speaker setup and score them against corrected transcripts | MPS (Nemotron needs Apple Silicon) |
| `listening_list.py` | Blind listening list of spots where two setups disagree, and its tally | — |
| `speaker_switch_eval.py` | Raw against corrected transcript: errors at speaker changes, counts only | — |
| `extract_pptx.py` | Pull text out of PowerPoint decks | — |
| `fidelity_check.py` | Backend/precision comparison harness | CPU, **XPU** |
| `benchmark_swissdial.py` | Swiss German model WER benchmark (Whisper and Cohere) | MPS, CUDA |
| `hf_transcribe.py` | Hugging Face backend library (imported, not run) | — |
| `diarization.py` | Speaker labelling for `--speakers`: pyannote or Nemotron (imported, not run) | — |
| `cohere_engine.py` | Cohere Transcribe engine for `-e cohere` (imported, not run) | — |
| `granite_engine.py` | Granite Speech Plus engine for `-e granite` (imported, not run) | — |
| `xpu_runtime.py` | Persistent Intel GPU kernel cache (imported, not run) | — |

## Prerequisites

- **Python 3.13** — pinned to `>=3.13,<3.14`. torch+xpu has no 3.14-compatible
  `triton-xpu` on Windows, so 3.14 is not usable here.
- **uv** package manager
- **ffmpeg** (for audio/video processing)
- **Accelerator** (optional but strongly recommended):
  - Apple Silicon Mac (M1 or newer) for Metal/MPS, **or**
  - NVIDIA GPU (RTX 20xx or newer) with a driver of version 580 or later on Linux or
    Windows, **or**
  - Intel Arc / Xe iGPU with a current Intel graphics driver for XPU
- **A local LLM server** (only for the LLM check in `deid_flag.py --llm`): an
  OpenAI-compatible server that pi links in `~/.pi/agent/models.json`, such as
  Unsloth Studio or the Strata llama.cpp server, **or** a recent Ollama from
  <https://ollama.com> (Gemma 4 needs a 2026 release; 0.13 from 2025 cannot load
  it). See *Setup for the LLM check*.

Dependency resolution covers macOS, Linux and Windows (`[tool.uv] environments` in
`pyproject.toml`). On Linux the PyPI torch wheel already carries its CUDA runtime, so
`uv sync` is enough; no extra is needed.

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

- **macOS** pulls `mlx-audio` (Apple-silicon only), the standard PyPI torch and the
  git build of transformers that carries Cohere Transcribe 2.0.
- **Linux** pulls the PyPI CUDA torch and transformers 5.27, which carries both
  `cohere_asr_v2` and `nemotron3_diarization`. `uv sync` needs no extra.
- **Windows** pulls transformers 5.27 like Linux, so it can run `cohere2` and
  Nemotron. PyPI torch on Windows is CPU-only, so pick the GPU build with an extra:

```bash
# NVIDIA: torch and torchaudio from https://download.pytorch.org/whl/cu132
uv sync --extra cuda
```

```bash
# Intel Arc / Xe iGPU: torch from https://download.pytorch.org/whl/xpu
# (no torchaudio there, so cohere2 is not available on XPU)
uv sync --extra xpu
```

The two extras cannot be combined. **`uv run` syncs too**, so a plain `uv sync` or
`uv run` on Windows swaps torch back to the CPU-only build and removes torchaudio.
Either pass the extra every time (`uv run --extra cuda transcribe.py ...`), or set
`UV_NO_SYNC=1` once on that machine so `uv run` leaves the environment alone; then
re-run `uv sync --extra cuda` yourself after pulling changes. On macOS the extras
change nothing.

The CUDA build of torch brings its own CUDA runtime, so the NVIDIA driver is all it
needs. The CUDA Toolkit is only required to build whisper.cpp with CUDA (see
[NVIDIA (CUDA) support](#nvidia-cuda-support)).

The German spaCy model is a project dependency (`de-core-news-sm`) and installs
with `uv sync`. For English formatting, add its model as well:

```bash
uv add https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

The first run of each model downloads it once: ~1.6 GB for the default Swiss German
model, ~3 GB for whisper.cpp `large-v3`, and the NLLB model on the first translation.

Verify an Intel GPU is visible to torch:

```bash
uv run python -c "import torch; print(torch.xpu.is_available())"
```

### Tests

```bash
uv run pytest
```

## Usage

`transcribe.py` has four main engines (plus `granite`, Apple Silicon only):

| | `--engine hf` (default) | `--engine cohere` | `--engine cohere2` | `--engine cpp` |
|---|---|---|---|---|
| Model | `Flurin17/whisper-large-v3-turbo-swiss-german` (any HF Whisper ID via `-m`) | `Flurin17/cohere-transcribe-swiss-german` | `CohereLabs/cohere-transcribe-2.0` | whisper.cpp `large-v3` (`tiny` … `turbo` via `-m`) |
| Best for | Swiss German speech → Standard German | Swiss German speech → Standard German | Swiss-accented Standard German, verbatim (interview default on Mac, Linux and Windows/NVIDIA) | Standard German, English, other languages |
| Word times | aligned from attention | estimated within each turn/chunk | from the model's aligner (10 ms head) | whisper.cpp token times |
| Devices | MPS, CUDA, XPU, CPU | MPS, CUDA, CPU | MPS, CUDA, CPU (Mac, Linux and Windows/NVIDIA) | Metal, CUDA, CPU |
| Speed (M4 Pro, 5 min interview) | ~21x real-time | ~22x; ~8x with `--speakers` | ~9x with `--speakers` (3 min demo) | ~12x real-time |
| Speed (RTX 3080 Ti, CUDA, bf16) | — | ~24–26x with `--speakers` (two interviews) | ~27x transcribing; with `--speakers`, 8 s for the 166 s demo with models cached (16.5 s with loading) | — |

On Linux and Windows/NVIDIA, `-e cohere2 --speakers` with the default Nemotron
diarizer is the interview pipeline (`interview.py` picks it automatically).

All engines share every other option:

```bash
# Swiss German -> Standard German text (default engine)
uv run transcribe.py interview.mp4
```

```bash
# Subtitles: srt, vtt, or json (segments with start/end in seconds)
uv run transcribe.py interview.mp4 -f srt
```

```bash
# Timestamp marker every 30 s (or --timestamp-interval 60)
uv run transcribe.py interview.mp4 -t
```

```bash
# Explicit output file instead of <input>_transcript.<ext> next to the input
uv run transcribe.py interview.mp4 -o transcripts/interview.txt
```

```bash
# Standard German or another language with whisper.cpp
uv run transcribe.py lecture.mp4 -e cpp -l de
```

```bash
uv run transcribe.py lecture.mp4 -e cpp -l en -m turbo
```

```bash
# Swiss German with the Cohere Transcribe fine-tune instead of Whisper
uv run transcribe.py interview.mp4 -e cohere --speakers 2
```

```bash
# Another Hugging Face checkpoint
uv run transcribe.py interview.mp4 -m Flix-AI/flix-swissgerman-full
```

```bash
# Label speakers: a fixed count, or auto to estimate it (see "Speaker labels")
uv run transcribe.py interview.mp4 --speakers 2
```

```bash
# Force a device: auto (default), cpu, cuda, mps/metal, xpu
uv run transcribe.py interview.mp4 -d cpu
```

```bash
# Languages accepted by -l (codes like de, en, fr, or names; auto to detect)
uv run transcribe.py --list-languages
```

Timestamped text output looks like this:

```
[00:00]
Wie ist die Arbeit der Organisationspsychologie? Okay, grüßt miteinander...

[00:30]
Eine Art wie man sich vorstellen kann, was Arbeit eigentlich für eine Rolle spielt...
```

### Notes on the Cohere engine

- Cohere Transcribe is not a Whisper derivative and emits no timestamps, so times
  come from the audio it is given: with `--speakers`, every diarized speaker turn
  is transcribed on its own, so speakers and turn boundaries come straight from
  the diarizer; without, the audio is cut at the quietest point near every 35 s.
  Word times inside a turn or chunk are spread by word length. That is good
  enough to split subtitle cues, but not for word-exact timing.
- Transcribing turn by turn picks up short backchannels ("Mhm.", "Ja.") as their
  own turns. Very short turns occasionally come back as a guessed word or two
  (laughter as "Amen.", a cut sentence as "nicht."). A turn of at most one second
  whose text is anything other than listener words ("Mhm", "Ja", "Genau", "Okay"
  and the like) is flagged like runaway decoding below, so it is marked in the
  Word document.
- `--bridge-interjections` (experimental, off by default) transcribes a speaker's
  talk in one piece across another speaker's turn of at most one second, with that
  turn silenced, and transcribes the short turn on its own. On three interview
  excerpts it reduced errors at speaker changes and words under the wrong speaker.
  In one excerpt it also changed words far from any interjection: listening showed
  that most of the words it added ("also", "so", restarts) are spoken and missing
  from the corrected transcript, but it also dropped spoken words elsewhere
  ("wie auch immer", "irgendwie so"). Those far-off changes come from where the
  35 s decoding chunks fall inside a long turn: shifting a turn's start by 2 s
  changes which fillers the model writes out, with or without bridging.
- Shorter decoding chunks do not help. With 20 s or 15 s instead of the
  processor's 35 s, the same three excerpts came out 2–5 points worse in word
  error rate with every diarizer setup: each extra chunk edge is another place
  where words get lost (one 15 s cut dropped 15 words in a row), and the model
  rewords more ("hat man" for "man hat"). Fillers such as "wie auch immer" were
  still dropped at times.
- Runaway decoding is reported, not repaired. A chunk or turn is flagged when
  decoding hits the 512-token limit, when the text is repetitive (compression
  ratio above 2.4), or when it holds more than 30 characters per second of audio.
  Each hit is printed at the end of the run as `Warning: check 00:12:03-00:12:38: …`,
  saved in `<input>_transcript.suspects.json`, and, with `--speakers -f json`,
  listed under `metadata.suspect_spans`. `transcript_to_docx.py --suspects` marks
  the stretch in the Word document (see "Word document"). A wrong guess of plausible
  length is not caught.
- No language detection: `-l` must name the language (default `de`).
- Licensed CC BY-NC 4.0, like the Whisper fine-tune. 4.1 GB download.

### Notes on the Swiss German Whisper model

- It normalizes Swiss German into Standard German rather than preserving dialect
  spelling. It is licensed CC BY-NC 4.0.
- Segment and subtitle times come from cross-attention word alignment, not the
  model's own timestamp tokens, which are seconds off on this fine-tune.
- Audio is cut into hard 30 s windows with no overlap, so a word straddling a cut
  can be garbled. Over a 1 h interview that is ~120 cuts and an estimated ~2 % WER
  floor. See section A1 of [mds/OPEN_POINTS.md](mds/OPEN_POINTS.md).
- `Flix-AI/flix-swissgerman-full` (full large-v3 fine-tune, bf16) is the model the
  fidelity measurements below were taken with; pass it with `-m` to compare.
- The HF engine has no `--list-languages` of its own; `-l` defaults to `de`, which is
  what the Swiss German fine-tunes are trained to emit.

## NVIDIA (CUDA) support

On Linux, `uv sync` is enough: the PyPI torch wheel bundles its CUDA 13.2 runtime. On Windows, use `uv sync --extra cuda`. Then check that torch sees the
GPU:

```bash
uv run python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name())"
```

It should print torch 2.15 with CUDA `13.2` (on Windows the version ends in
`+cu132`, and torchaudio, from the same index, carries the same suffix).
Every platform runs the same torch release, so transcripts from the Mac, Linux and
Windows differ only by device and precision. `-d auto` then picks CUDA for the `hf`,
`cohere` and `cohere2` engines, diarization, and `translate.py`. If an NVIDIA GPU is
present but torch has no CUDA, the scripts print a warning saying so instead of
falling back to CPU silently. Avoid the swap back to CPU torch with:

```powershell
setx UV_NO_SYNC 1
```

Diarization prints `Diarizing ... on cuda` when it uses the GPU. Nemotron runs
entirely on the GPU; pyannote's clustering step still runs on CPU, and Task Manager's
default GPU graph ("3D") does not show CUDA work; switch one graph to "Cuda" or
"Compute", or run `nvidia-smi -l 1`.

**Measured on Windows/NVIDIA (2026-12-10).** RTX 3080 Ti, torch 2.14.1+cu130,
transformers 5.27.0, torchaudio 2.11.0+cu130, bf16 (before the move of every
platform to torch 2.15; to be rerun). On the 166 s demo interview,
`-e cohere2 --speakers 2` gave 351 words in 16.5 s (10.6x real time) and the same
four turns with the same two speakers as the Mac and Linux runs; Nemotron's
intervals match the Mac's MLX run to within 10 ms. About 10 s of
that is startup (6 s loading Cohere 2.0 from disk, 3 s the first Nemotron call);
transcription alone was 6.1 s, or 27x real time, slightly faster than the Linux
number. Two runs of the same command were identical. Nemotron warm takes 1.1 s
for the demo. `-e cohere --speakers 2 --diarizer pyannote` reproduced the known
2:36–2:54 loop, so the guards behave as documented. Name flagging (spaCy + both
GLiNER models) loads and runs on the same machine. The word count still differs
from the Linux record (351 against 349) although the turns do not; the suspects
— bf16 kernels of torch 2.14 against 2.11 — and how to settle it are in
[mds/OPEN_POINTS.md](mds/OPEN_POINTS.md), F2.

**bf16 is the default on CUDA** where the GPU supports it (RTX 30xx and newer).
The Swiss German checkpoints are stored in bf16, so the weights run unchanged with
no fp16 overflow risk. Older cards fall back to fp16.

**whisper.cpp (`-e cpp`) needs its own CUDA build.** The pywhispercpp wheel on PyPI
is CPU-only on Windows, and CUDA support is fixed when the package is compiled.
Without the CUDA build, `-e cpp` prints a warning and runs on CPU. To build it,
install the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) and the
Visual Studio Build Tools (workload "Desktop development with C++"), then in
PowerShell:

```powershell
setx GGML_CUDA 1
setx UV_NO_BINARY_PACKAGE pywhispercpp
```

Open a new terminal so the variables apply, then rebuild:

```powershell
uv sync --extra cuda --reinstall-package pywhispercpp
```

`UV_NO_BINARY_PACKAGE` keeps later `uv sync` and `uv run` calls from replacing the
build with the CPU wheel. Check that the build has CUDA:

```bash
uv run python -c "import _pywhispercpp as p; print(p.whisper_print_system_info())"
```

The output should include `CUDA`. Both variables are machine-wide, so they also
affect the ordinary `uv sync`: from a shell without the Visual Studio environment
(`vcvars64.bat`) the CMake build fails with `CMAKE_C_COMPILER not set`.

**To undo this** (no whisper.cpp on CUDA, keep the prebuilt CPU wheel), remove the
variables from PowerShell — `setx VAR ""` leaves an empty entry behind, `$null`
deletes it:

```powershell
[Environment]::SetEnvironmentVariable('GGML_CUDA', $null, 'User')
[Environment]::SetEnvironmentVariable('UV_NO_BINARY_PACKAGE', $null, 'User')
```

Open a new terminal and run `uv sync --extra cuda --reinstall-package pywhispercpp`
to be sure the wheel replaced the local build. Nothing else in the project depends
on those variables — `-e hf`, `-e cohere`, `-e cohere2` and the diarizers use the
`transformers`/torch stack.

## Intel Xe iGPU (XPU) support

Intel GPU acceleration goes through PyTorch's XPU backend, which is wired into
the default `hf` engine of `transcribe.py` and into `fidelity_check.py`. Auto-detect
order is CUDA > XPU > MPS > CPU; whisper.cpp (`-e cpp`) has no Intel GPU path and
runs on CPU there.

```bash
uv run transcribe.py interview.wav --device xpu
```

Three XPU-specific behaviours are worth knowing about.

**fp32 is the default on XPU**, unlike CUDA (bf16, or fp16 on older cards) and MPS (fp16). Xe-LPG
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

## Model benchmark

`benchmark_swissdial.py` scores Swiss German checkpoints on the bundled SwissDial
samples (`tests/swiss-dial-samples`, 75 clips with Standard German references
across 8 dialects): word error rate after lowercasing and stripping punctuation.

```bash
# Default: flurin, flix, and cohere; also available: apex, vanilla
uv run benchmark_swissdial.py
```

```bash
# Quick smoke test
uv run benchmark_swissdial.py --models flurin cohere --limit 3
```

`cohere` is `Flurin17/cohere-transcribe-swiss-german`, a Cohere Transcribe
fine-tune rather than a Whisper derivative (4.1 GB download); see "Notes on the
Cohere engine". The scoring does not normalize numbers, so "3 zu 2" against a reference "drei zu
zwei" counts as two errors for every model.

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
anything. See sections B and G of [mds/OPEN_POINTS.md](mds/OPEN_POINTS.md).

## Speaker labels

`--speakers N` (or `--speakers auto`) runs a local diarizer alongside any engine
and labels every word with a speaker. On Apple Silicon that is NVIDIA Nemotron 3
Diarization through MLX; on Linux and Windows, through Transformers on CUDA, XPU or
CPU (see below); anywhere else it is pyannote Community-1. `--diarizer
pyannote` or `--diarizer nemotron` picks one. Words are grouped into speaker
turns:

```
[00:01:04.640 --> 00:01:06.620] SPEAKER_01: Nein, alles klar,
```

Before the first run with pyannote (Nemotron needs no token):

1. Accept the access conditions for
   [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1).
2. Create a read token at <https://huggingface.co/settings/tokens>.
3. Export it for the current shell. Never add the token to this repository.

```bash
export HF_TOKEN="hf_..."
```

```bash
uv run transcribe.py interview.mp3 --speakers 2 --speaker-name SPEAKER_00=Anna --speaker-name SPEAKER_01=Ben
```

Labels are numbered by first appearance. All output formats work: `txt` gives one
timestamped line per turn (`-t` is ignored), `srt`/`vtt` prefix each cue with the
speaker, and `json` keeps every word with its time, speaker, detected overlap, and
the raw diarization intervals.

How words are matched to speakers: a word goes to the speaker turn that overlaps its
first 0.6 s most. Aligned words only have a start time, so their nominal end runs up
to the next word and would otherwise reach across the pause into a reply. Words that
fall outside every turn (typically the first word of a 30 s chunk, which alignment
pins to the chunk start) take the nearest labelled word's speaker; the JSON marks
them `inferred_speaker`.

Diarization runs on CUDA or MPS. **On an Intel iGPU, pyannote runs on the CPU** (it
has no XPU path here) **and Nemotron on XPU**, which has not been tried on an Intel
machine yet. `-e cpp --speakers` switches
whisper.cpp to word-level output.

### Nemotron, the default diarizer

On Apple Silicon, `--speakers` uses
[NVIDIA Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization),
run through MLX from
[mlx-community/Nemotron-3-Diarization](https://huggingface.co/mlx-community/Nemotron-3-Diarization)
(about 200 MB, downloaded on first use, no token needed). On Linux and Windows the
same NVIDIA checkpoint runs through Transformers
([`nvidia/Nemotron-3-Diarization`](https://huggingface.co/nvidia/Nemotron-3-Diarization),
cached after the first download) on CUDA, XPU, or CPU. Machines without MLX or
transformers 5.27 (or run with `--diarizer pyannote`) use pyannote
Community-1, which needs `HF_TOKEN`. To use pyannote anyway:

```bash
uv run transcribe.py interview.m4a -e cohere --speakers 2 --diarizer pyannote
uv run interview.py --diarizer pyannote
```

The model gives a probability for each of up to eight speaker slots every 10 ms. A
slot counts as speaking above 0.5. Where two speak at once, the more probable one
gets the stretch; the overlap is still recorded in the JSON output. With
`--speakers N`, only the N slots that speak longest are kept, so `--speakers 2`
drops a stray third voice instead of labelling it. The model card names no German
in its training data, and long recordings are processed in 30 s windows with a
speaker memory, so check an hour-long interview for speakers swapping labels.

Why it is the default (2026-11-23, three interviews, 155 min, one of them a phone
call with a quieter interviewee):

- In a blind listening test of spots where the two disagreed
  (`listening_list.py`), Nemotron's version was right at 24 spots and pyannote's
  at 10; at the 9 spots where they gave words to different speakers, Nemotron was
  right every time. That held for the phone interview too (8 to 2).
- Against the corrected transcripts it put half as many words under the wrong
  speaker (60 against 118), missed 5 speaker changes instead of 16, and found 21
  of 24 short turns instead of 14.
- It diarizes an hour in about 6 s, against about 2.5 min for pyannote.

Its word error rate against the corrected transcripts was higher (10.9 % against
7.7 %). Those transcripts were edited from pyannote output, though, and the
listening test showed they kept pyannote's errors at many of the spots where they
agree with it.

### Word document

`transcript_to_docx.py` turns the `--speakers` text output into a `.docx` for
reading and correcting. Each speaker change starts with the speaker's name in colour,
and every turn opens with its start time in small grey type so passages can be found
in the audio.

```bash
uv run transcript_to_docx.py interview_transcript.txt --speaker-name SPEAKER_00=Interviewerin --speaker-name SPEAKER_01=Befragte
```

Names given here override any already in the file. Once the transcript has been
checked against the audio, hide the timestamps in Word: they use their own character
style, `Transcript Timestamp`, so setting that style to Hidden removes all of them and
keeps the corrections. `--no-timestamps` leaves them out from the start, but rerunning
from the `.txt` discards edits made in Word. The output goes next to the input by
default (`-o` to change; `--title ''` drops the heading).

Several transcripts can be given at once. To rebuild the Word documents for a folder
from the files already there (for example after deleting the `.docx`), pass the
transcripts and a bare `--flags`, which reads the `.flags.json` next to each one:

```bash
uv run transcript_to_docx.py ba_tempfiles/*_transcript.txt --flags --speaker-name SPEAKER_00=Interviewerin --speaker-name SPEAKER_01=Befragte
```

Give the transcripts first: a bare `--flags` placed before them takes the first one
as its file.

If `transcribe.py -e cohere` flagged stretches where decoding may have gone wrong, it
leaves an `interview_transcript.suspects.json` next to the transcript. These are not
marked in the Word document by default: with speaker turns every very short turn is
listed, which gave over 100 marks per interview, often on a whole turn where only
the part at the speaker change was in doubt. `--suspects` turns the marks on (red
with a wavy underline, each with a Word comment giving the time range and the
reason); `--suspects FILE` names another file.

### Extracting one speaker's turns

`extract_speaker.py` reads Word documents from `transcript_to_docx.py`, including
ones corrected in Word, and writes every turn by one speaker (default
`Interviewerin`) as a tab-separated table: file, start time, text. Turns of fewer
than three words, such as "Mhm." or "Ja, genau.", are skipped.

```bash
uv run extract_speaker.py interview1.docx interview2.docx -o interviewerin.tsv
```

`-s Befragte` picks another speaker (the name as it appears in the document,
case-insensitive), `--min-words` changes the minimum length, and without `-o` the
table goes to the terminal. Hyphenated words like "Excel-Tabelle" count as one
word. The time column stays empty for documents written with `--no-timestamps`.

### Measuring errors at speaker changes

`speaker_switch_eval.py` compares a raw transcript with its corrected version, both
as Word documents from `transcript_to_docx.py` or as `--speakers` `.txt` files. It
prints only counts and rates, never transcript text or speaker names, so the output
can be shared when the interviews cannot.

```bash
uv run speaker_switch_eval.py interview_raw.docx interview_corrected.docx
```

It reports the word error rate overall and by distance to the nearest speaker
change, how many correctly heard words sit under the wrong speaker, how many
speaker changes are in the same place, shifted, missing or added, and what became
of turns of three words or fewer. `--near` sets how many words on either side of a
change count as near it (default 5), `--short` the short-turn length, and
`--json FILE` saves the numbers, for example to compare two diarization setups
against the same corrected transcript.

Words are compared lowercased, without punctuation and with `ß` as `ss`. Numbers
are not folded (`80` against `achtzig` is an error), and names replaced during
anonymization count as errors too, so compare versions from before that step. A
reference made by correcting the raw transcript leans towards that transcript:
errors nobody noticed are not counted.

### Comparing speaker setups on whole interviews

`compare_setups.py` transcribes each interview in a folder with several speaker
setups and scores every result against the interview's corrected Word document.
Put the audio and the corrected documents in one folder, paired by name
(`NB01.m4a` with `NB01.docx` or `NB01 korrigiert.docx`). `ba_testing/` is
git-ignored, so a folder inside it stays out of the repository:

```bash
uv run compare_setups.py ba_testing/full
```

The setups are `pyannote`, `pyannote+bridge`, `nemotron`, `nemotron+bridge`
(`--bridge-interjections`) and `none` (no diarization). `--setups nemotron
pyannote` runs only some of them. Each diarizer runs once per interview and is
shared by its two setups. Plan for several minutes per setup and audio hour on
the M4 Pro. Finished setups are skipped on a rerun, so an interrupted run
continues where it stopped. `--score-only` rescores without transcribing, for
example after fixing a corrected document, and `--force` transcribes again.

Everything goes to `FOLDER/comparison/`:

- `summary.md` and `summary.csv`: one row per interview and setup, then totals
  per setup over all interviews. They cover word error rate (overall, near speaker
  changes, away from them), words under the wrong speaker, speaker changes found,
  shifted, missing or extra, short turns found, lost and inserted stretches,
  flagged short turns, and run time. Counts only, no transcript text. `summary.md`
  ends with a key to the columns.
- `<interview>/<setup>_transcript.txt`, with `.json` and `.suspects.json`: the raw
  transcripts. Turn one into a Word document to listen to a passage:
  `uv run transcript_to_docx.py ba_testing/full/comparison/NB01/nemotron_transcript.txt`.
- `<interview>/diarization_<diarizer>.json` and `timings.json`: the cached speaker
  turns and the run times.

Each raw transcript is cut to the stretch it shares with the correction, so small
talk that was recorded but not corrected does not count (the `trimmed raw`
column). The caveats of `speaker_switch_eval.py` apply: the corrected transcripts
lean towards the raw transcript they were edited from, and spoken fillers nobody
typed count against the setups that hear them.

#### Listening to where two setups disagree

The corrected transcripts were edited from one raw transcript, so word error
rates favour the setup that produced it. To decide between two setups without
that bias, listen to the places where they disagree. `listening_list.py` lists
them blind: which setup's version is A and which is B is drawn at random for each
spot, and the corrected text is not shown.

```bash
uv run listening_list.py make ba_testing/full
```

This writes `comparison/listening_list.docx` (with its key in
`listening_list.key.json`). Per interview it lists every spot where the two
setups give words to different speakers, plus 25 spots drawn at random where they
wrote different words. Spots that differ only in fillers ("Mhm", "also", "ja") are
left out unless you pass `--fillers`. Each spot has the time to listen from (an
estimate; the spot can come up to about 15 s later) and versions A and B, with the
differing words in bold and `[speaker]` at every change. Write A, B, `beide`
(both right) or `keine` (neither) in the "Gehört" column, save, then:

```bash
uv run listening_list.py tally ba_testing/full
```

For each interview and overall, the tally counts how often only the first setup,
only the second, both or neither was right. It splits the counts into word and
speaker spots, and by which version the corrected transcript had. Counts only.
`--first` and `--second` pick the setups (default `pyannote` and `nemotron`),
`--sample` the number of word spots, and `make` refuses to overwrite a list that
may hold verdicts unless you pass `--overwrite`.

### Flagging names for de-identification

`deid_flag.py` marks names of persons, places and organizations for a reviewer to
anonymize. Occupations and dates are left alone. It runs two GLiNER models
(`urchade/gliner_multi_pii-v1`, `fastino/gliner2.5-multi-v1`) through Presidio
plus spaCy's German NER, then searches for every name it found in all the
transcripts given, so a name caught once is flagged everywhere. With `--llm`, a
local LLM then drops flags that are clearly not names (job titles, generic
nouns). The model name picks the server: a model listed in pi's
`~/.pi/agent/models.json` is asked over its OpenAI-compatible endpoint, any other
name goes to a local Ollama server. Both paths talk to a server on this machine
only:

```bash
uv run deid_flag.py interview1.txt interview2.txt --seeds known_names.txt --llm swift-iq2_xs
uv run transcript_to_docx.py interview1.txt --flags interview1.flags.json
```

The `.flags.json` keeps the LLM's verdict and reason for each flag, and lists the
flags it dropped under `dropped` so its judgement can be checked. `--detectors`
picks a subset of `gliner,gliner2,spacy`.

The Word document highlights persons in yellow, places in green and organizations
in turquoise. `--seeds` is optional: names known in advance (participants, schools,
towns), one per line, optionally `LOCATION<TAB>name`. `--threshold` (default 0.5)
trades missed names against false flags. `--key` scores the flags against an answer
key, e.g. the synthetic interview in `tests/fixtures`:

```bash
uv run deid_flag.py tests/fixtures/deid_synthetic_interview.txt --key tests/fixtures/deid_synthetic_interview_entities.tsv
```

On that interview, with all three detectors and `--llm swift-iq2_xs` on the
Strata server: every person and place mention flagged, 36 of 38 organization
mentions (the LLM drops the generic "Berufsbildungsamt" and "Schulrat"), no
occupation flagged, and 113 of the 115 flags are real names. `--llm gemma4:12b`
through Ollama gets the same 113 real names and the same organization recall, out
of 117 flags. `--llm unsloth/gemma-4-12B-it-qat-GGUF` in Unsloth Studio keeps 117
flags, 114 of them real names, and misses only "Schulrat" (37 of 38 organization
mentions). Repeating a run is not bit-identical: `temperature 0` does not make
llama.cpp deterministic under speculative decoding, and one run flagged two dates
("Juni 2023", "Februar 2024") that the next run dropped. Without `--llm`, recall
is 100% everywhere but only about 60% of the flags are names.

**Setup for the LLM check.** A model that pi links in `~/.pi/agent/models.json`
needs nothing installed for this script: it reads the endpoint, API key and output
cap from that file and asks the server that is already running. `swift-iq2_xs` is
the Strata server on the Windows GPU machine; on the Mac it is
`unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF:UD-Q4_K_XL` in Unsloth Studio (start
Studio with the model loaded first; it serves `http://127.0.0.1:8888/v1`). It
replaces Gemma 4 12B as the Mac default because it is a 4B-class model with a much
smaller memory footprint; its results on the synthetic interview are not measured
yet (see `mds/OPEN_POINTS.md`, E2). Gemma stays listed in `models.json` and still
works with `--llm unsloth/gemma-4-12B-it-qat-GGUF`. The `apiKey` is read as pi
reads it: `!command` runs the command and uses its output, the name of a set
environment variable uses that variable, anything else is the key itself.
`interview.py` offers the first of these two models that `models.json` lists.
A machine without such a server uses the Ollama path; install Ollama (see
Prerequisites) and pull the model once:

```bash
ollama pull gemma4:12b
```

Any other Ollama model name works with `--llm`. The script refuses a URL that is
not on this machine, and the gliner2 package's cloud API client is never used, so
transcripts stay local. Unsloth Studio accepts the same requests as Strata. The
Strata model is a reasoning model; the requests ask
for no reasoning, which is what keeps the check fast, and `--llm-think` leaves
reasoning on. On Ollama, `--llm-think` is the only switch: it made a run about
four times slower here without better results.

**When the LLM server is not running.** On a GPU machine the Strata server is
usually closed during transcription to leave the VRAM to Cohere. `deid_flag.py`
checks the server at the start and, if it is down, says so and runs detection
first. When the LLM check is due it waits: it retries every 10 s, Enter retries at
once, and `s` then Enter skips the check (every flag is kept; the `.flags.json`
then records `"llm": null`). If the server drops mid-run, the check waits again and
repeats the failed turn. Without a terminal (output piped to a log) it waits up to
30 min, or `--llm-wait MINUTES`, then continues without the check.

**Several turns per call.** By default every flagged turn is its own LLM call, so
a 250-turn interview means 250 prompts to read. On a server with slow prompt
processing (e.g. a mixture-of-experts model with experts in system memory), reading
dominates, and batching consecutive turns cuts the number of prompts:

```bash
uv run deid_flag.py interview.txt --llm swift-iq2_xs --llm-turns 10 --llm-context 65536
```

`--llm-context` is the server's context window; batches are packed to fit it, with
room for the answer (about 40 tokens per flag). For Strata, set it to the window the
server runs with; for Ollama it is also the window Ollama allocates, so larger values
cost memory. A batch also stays within the output cap in `models.json`
(`maxTokens`). On the synthetic interview, 10 turns per call means 3 calls instead
of 26. The verdicts' quality with batching has not been measured yet: compare a run
against the answer key (`--key`, above) before relying on it.

**Downloads** (once, on the first run): about 1.1 GB each for the two GLiNER
models from Hugging Face. `swift-iq2_xs` needs no download, the Strata server has
the weights. `gemma4:12b` through Ollama needs 7.7 GB. No Hugging Face token is
needed.

**Memory and time** (M4 Pro, 24 GB, 20-minute interview, `--llm gemma4:12b`):

| Step | Peak memory | Time |
|---|---|---|
| Detection (GLiNER ×2, spaCy, CPU) | ~5 GB | ~45 s |
| LLM check (`gemma4:12b`, Metal) | 8 GB, growing to ~16 GB over a run | ~3 min |

16 GB of unified memory is enough for detection alone; with `--llm gemma4:12b`,
plan on 24 GB and close other large applications. Ollama's memory grows as it
caches across calls; the model itself needs about 8 GB with the 8K-token context
the script requests. The time scales with the number of turns (one LLM call per
turn), so a 90-minute interview takes about 15 minutes.

The Strata path keeps the weights resident in the server (about 3.5 GB there) and
leaves the script at detection memory: 26 turns of the synthetic interview took
about 2 min of LLM checking on a CPU-only Windows machine. With Unsloth Studio on
the M4 Pro, the whole synthetic run (detection plus 26 LLM calls) took 4.5 min;
Studio holds the 12B model in memory alongside the script, which strains 24 GB. One LLM call per turn
means the same scaling with interview length.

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

`translate.py` supports `auto`, `cuda`, `mps`, and `cpu` (fp16 on GPUs). It has no
XPU path, so it runs on the CPU on an Intel iGPU machine.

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

**Apple M4 Pro — `transcribe.py` default engine, Flurin turbo fine-tune on MPS fp16:**
- 4-minute Swiss German recording: ~11 s including model load (~21x real-time)

**Intel Core Ultra 7 255U, Xe-LPG iGPU — `hf` engine, whisper-large-v3 fine-tune:**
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

Every input is decoded through ffmpeg to 16 kHz mono, so WAV files at any sample
rate, bit depth, or channel count work.

## Example Workflows

### Interview to Word document

```bash
# Step 1: Cohere 2.0 transcript with speaker turns (Nemotron needs no token)
uv run transcribe.py interview.m4a -e cohere2 --speakers 2
```

```bash
# Step 2: Word document with speaker names and subtle start times
uv run transcript_to_docx.py interview_transcript.txt --speaker-name SPEAKER_00=Interviewerin --speaker-name SPEAKER_01=Befragte
```

Result: `interview_transcript.docx`. Speaker labels are numbered by first appearance,
so check in the `.txt` who `SPEAKER_00` is before naming. After the text is checked
against the audio, hide the `Transcript Timestamp` style in Word (see "Word document").

To prepare de-identification, flag the names first and build the document with them
highlighted (see "Flagging names for de-identification"):

```bash
# Step 2 instead: flag names, then the Word document with highlights
uv run deid_flag.py interview_transcript.txt --llm swift-iq2_xs
uv run transcript_to_docx.py interview_transcript.txt --flags interview_transcript.flags.json --speaker-name SPEAKER_00=Interviewerin --speaker-name SPEAKER_01=Befragte
```

Correct the transcript text before flagging: the flags point at character
positions, so `transcript_to_docx.py` refuses a `.flags.json` from an older version
of the `.txt`.

### Basic Transcription

```bash
uv run transcribe.py "./lectures/introduction.mp4" -e cpp -l de
```

Output: `lectures/introduction_transcript.txt`, written next to the input. Processing
time for a 60-minute lecture: ~5-6 minutes on M4 Pro.

### Complete Pipeline with Timestamps and Formatting

```bash
# Step 1: Transcribe with timestamps every 30 seconds
uv run transcribe.py "./lecture.mp4" -t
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
uv run transcribe.py sample.wav --device xpu
```

```bash
# Then run the real audio
uv run transcribe.py interview.wav --device xpu
```

### Quick Processing for Long Videos

```bash
uv run transcribe.py "./3hour_lecture.mp4" -e cpp -m medium -l de -t --timestamp-interval 60
```

Processing time: ~15-20 minutes on M4 Pro, versus ~30-35 min with large-v3.

## Device Diagnostics

`transcribe.py` prints the engine, model, and device it picked, e.g.
`Loading Flurin17/whisper-large-v3-turbo-swiss-german on mps (torch.float16)...` or
`Loading whisper.cpp model large-v3 on metal...`.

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
- Check the `Loading ... on <device>` line names your GPU
- With `-e cpp`, use a smaller model (medium, small) for faster processing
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
  PyPI instead of Intel's index — re-run `uv sync --extra xpu`
- Update the Intel graphics driver
- Fall back with `--device cpu`

**XPU out of memory during load:**
- Loading is already staged through the checkpoint dtype to halve peak memory
- Avoid `device_map`; it triggers a single oversized allocation that Level Zero rejects
- Use `--device cpu` for the reference run

**CUDA not detected on NVIDIA system:**
- Check that `torch.version.cuda` prints `13.2` (on Windows, that `torch.__version__`
  ends in `+cu132`); if not, run `uv sync --extra cuda` on Windows or `uv sync` on Linux
- Verify `nvidia-smi` works and reports driver 580 or later
- For `-e cpp`, the pywhispercpp build itself needs CUDA (see
  [NVIDIA (CUDA) support](#nvidia-cuda-support))
- Force CUDA usage: `uv run transcribe.py video.mp4 -d cuda`
- If it still fails, fall back to CPU: `uv run transcribe.py video.mp4 -d cpu`

**`-e cohere2` is rejected on Windows ("needs transformers with cohere_asr_v2 and
torchaudio"):**
- Run `uv sync --extra cuda`. transformers 5.27 comes from PyPI either way; what
  the CUDA extra adds is torchaudio (and the CUDA build of torch). A plain
  `uv sync` or `uv run` removes torchaudio again.
- Check: `uv run python -c "import transformers, torchaudio; print(transformers.__version__, torchaudio.__version__)"`
  should print `5.27.0` and a `+cu132` torchaudio.
- `uv run interview.py` only offers Cohere 2.0 when both are present; otherwise it
  offers the Cohere 1 fine-tune.

**`uv sync` fails building pywhispercpp (`CMAKE_C_COMPILER not set`):**
- `GGML_CUDA=1` and `UV_NO_BINARY_PACKAGE=pywhispercpp` are still set from the
  whisper.cpp CUDA recipe, and the build needs a Visual Studio developer shell.
- Either open one (`vcvars64.bat`) before `uv sync --extra cuda --reinstall-package
  pywhispercpp`, or remove both variables for good:

```powershell
[Environment]::SetEnvironmentVariable('GGML_CUDA', $null, 'User')
[Environment]::SetEnvironmentVariable('UV_NO_BINARY_PACKAGE', $null, 'User')
```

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
  - Hugging Face Transformers (`transcribe.py` default engine and `--speakers`,
    `fidelity_check.py`; shared code in `hf_transcribe.py`) — Safetensors models, MPS/CUDA/XPU
  - whisper.cpp via pywhispercpp (`transcribe.py -e cpp`) — GGML models, Metal/CUDA
- **GPU frameworks:**
  - Metal Performance Shaders (MPS) for Apple Silicon
  - CUDA for NVIDIA GPUs
  - SYCL / Level Zero via `torch.xpu` for Intel Xe iGPUs
- **Audio processing:** ffmpeg
- **Diarization:** NVIDIA Nemotron 3 Diarization through mlx-audio on Apple
  Silicon and through Transformers on NVIDIA GPUs (Linux and Windows) or XPU;
  pyannote speaker-diarization-community-1 as the fallback; all run locally
- **Translation:** Hugging Face Transformers with direct NLLB seq2seq generation
- **NLP processing:** spaCy with language-specific models
- **GPU detection:** `nvidia-smi` for CUDA, `torch.xpu.is_available()` for Intel,
  system architecture check for Metal
- **Transformers versions:** the lock file resolves 5.27.0 on Linux and Windows
  (needs `cohere_asr_v2` and `nemotron3_diarization`) and the pinned git build
  5.28.0.dev0 on macOS. Generation behaviour can differ between minor versions, so
  keep fidelity comparisons within one platform until macOS moves to a release —
  see section F2 of [mds/OPEN_POINTS.md](mds/OPEN_POINTS.md).

## License

The code in this repository is released under the [MIT License](LICENSE). The models it
downloads have their own licenses: the Swiss German Cohere and Whisper fine-tunes and the
NLLB translation model are CC BY-NC 4.0 (non-commercial use only), and the pyannote,
Nemotron, GLiNER and LLM weights each come with the terms on their model cards.
