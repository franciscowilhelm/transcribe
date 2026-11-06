# Whisper Transcription

Audio/video transcription with Whisper on Apple Silicon (MPS/Metal), NVIDIA (CUDA),
and Intel Xe iGPUs (XPU). The default model transcribes **Swiss German speech into
Standard German text**; whisper.cpp is available for other languages.

Open questions, measurements, and decisions from the Intel iGPU port are tracked in
[mds/OPEN_POINTS.md](mds/OPEN_POINTS.md).

## Quick Start

```bash
uv sync
```

On Windows, add the GPU build of torch: `uv sync --extra cuda` for NVIDIA or
`uv sync --extra xpu` for Intel (see [Installation](#installation)).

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

For the LLM check it offers what it can find on the machine: the Strata model when
pi links it, and any text-only OpenVINO export already in the Hugging Face cache,
to run on the iGPU with no server (see *No server* below). With nothing found it
asks for a model name, as before.

The same steps by hand: Cohere with speaker labels, then a Word document for
checking against the audio:

```bash
uv run transcribe.py interview.m4a -e cohere --speakers 2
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
| `deid_flag.py` | Flag person, place and organization names for de-identification | CPU; LLM check also **XPU**/NPU via OpenVINO |
| `extract_speaker.py` | One speaker's turns from transcript Word documents, as a TSV table | — |
| `extract_pptx.py` | Pull text out of PowerPoint decks | — |
| `fidelity_check.py` | Backend/precision comparison harness | CPU, **XPU** |
| `benchmark_swissdial.py` | Swiss German model WER benchmark (Whisper and Cohere) | MPS, CUDA |
| `hf_transcribe.py` | Hugging Face backend library (imported, not run) | — |
| `diarization.py` | pyannote speaker labelling for `--speakers` (imported, not run) | — |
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
  - NVIDIA GPU (RTX 20xx or newer) with a driver of version 580 or later, **or**
  - Intel Arc / Xe iGPU with a current Intel graphics driver for XPU
- **Ollama** (only for the LLM check in `deid_flag.py --llm`): a recent version
  from <https://ollama.com>. Gemma 4 needs a 2026 release; 0.13 from 2025 cannot
  load it. Not needed when `--llm` names a model that pi links in
  `~/.pi/agent/models.json` (see *Setup for the LLM check*), nor with
  `--llm-device`, which needs no server at all (see *No server*).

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
- **Windows** pulls `openvino`, `openvino-genai`, and `optimum-intel`. PyPI torch on
  Windows is CPU-only, so pick the GPU build with an extra:

```bash
# NVIDIA: torch from https://download.pytorch.org/whl/cu130
uv sync --extra cuda
```

```bash
# Intel Arc / Xe iGPU: torch from https://download.pytorch.org/whl/xpu
uv sync --extra xpu
```

The two extras cannot be combined. **`uv run` syncs too**, so a plain `uv sync` or
`uv run` on Windows swaps torch back to the CPU-only build. Either pass the extra
every time (`uv run --extra cuda transcribe.py ...`), or set `UV_NO_SYNC=1` once on
that machine so `uv run` leaves the environment alone; then re-run
`uv sync --extra cuda` yourself after pulling changes. On macOS the extras change
nothing.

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

`transcribe.py` has three main engines:

| | `--engine hf` (default) | `--engine cohere` | `--engine cpp` |
|---|---|---|---|
| Model | `Flurin17/whisper-large-v3-turbo-swiss-german` (any HF Whisper ID via `-m`) | `Flurin17/cohere-transcribe-swiss-german` | whisper.cpp `large-v3` (`tiny` … `turbo` via `-m`) |
| Best for | Swiss German speech → Standard German | Swiss German speech → Standard German | Standard German, English, other languages |
| Word times | aligned from attention | estimated within each turn/chunk | whisper.cpp token times |
| Devices | MPS, CUDA, XPU, CPU | MPS, CUDA, CPU | Metal, CUDA, CPU |
| Speed (M4 Pro, 5 min interview) | ~21x real-time | ~22x; ~8x with `--speakers` | ~12x real-time |
| Speed (RTX 3080 Ti, CUDA, bf16) | — | ~24–26x with `--speakers` (two interviews) | — |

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
  pyannote; without, the audio is cut at the quietest point near every 35 s.
  Word times inside a turn or chunk are spread by word length. That is good
  enough to split subtitle cues, but not for word-exact timing.
- Transcribing turn by turn picks up short backchannels ("Mhm.", "Ja.") as their
  own turns. Very short turns occasionally come back as a guessed word or two.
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

After `uv sync --extra cuda`, check that torch sees the GPU:

```bash
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name())"
```

The version should end in `+cu130`. `-d auto` then picks CUDA for the `hf` and
`cohere` engines, diarization, and `translate.py`. If an NVIDIA GPU is present but
torch has no CUDA, the scripts print a warning saying so instead of falling back to
CPU silently. Avoid the swap back to CPU torch with:

```powershell
setx UV_NO_SYNC 1
```

Diarization prints `Diarizing ... on cuda` when it uses the GPU. Its clustering
step still runs on CPU, and Task Manager's default GPU graph ("3D") does not show
CUDA work; switch one graph to "Cuda" or "Compute", or run `nvidia-smi -l 1`.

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

The output should include `CUDA`.

## Intel Xe iGPU (XPU) support

Intel GPU acceleration goes through PyTorch's XPU backend, which is wired into
the default `hf` engine of `transcribe.py` and into `fidelity_check.py`. Auto-detect
order is CUDA > XPU > MPS > CPU; whisper.cpp (`-e cpp`) has no Intel GPU path and
runs on CPU there.

```bash
uv run transcribe.py interview.wav --device xpu
```

Three branch-specific behaviours are worth knowing about.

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
anything. See sections B1c and D of [mds/OPEN_POINTS.md](mds/OPEN_POINTS.md).

## Speaker labels

`--speakers N` (or `--speakers auto`) runs the local pyannote Community-1 pipeline
alongside any engine and labels every word with a speaker. Words are grouped into
speaker turns:

```
[00:01:04.640 --> 00:01:06.620] SPEAKER_01: Nein, alles klar,
```

Before the first run:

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

Diarization runs on CUDA or MPS. **On the Intel box it runs on CPU**; pyannote has no
XPU path here. `-e cpp --speakers` switches whisper.cpp to word-level output.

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

### Flagging names for de-identification

`deid_flag.py` marks names of persons, places and organizations for a reviewer to
anonymize. Occupations and dates are left alone. It runs two GLiNER models
(`urchade/gliner_multi_pii-v1`, `fastino/gliner2.5-multi-v1`) through Presidio
plus spaCy's German NER, then searches for every name it found in all the
transcripts given, so a name caught once is flagged everywhere. With `--llm`, a
local LLM then drops flags that are clearly not names (job titles, generic
nouns). The model name picks the backend: a model listed in pi's
`~/.pi/agent/models.json` is asked over its OpenAI-compatible endpoint, any other
name goes to a local Ollama server, and with `--llm-device` the model runs inside
this process with no server at all. Every path stays on this machine:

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
of 117 flags. Repeating a run is not bit-identical: `temperature 0` does not make
llama.cpp deterministic under speculative decoding, and one run flagged two dates
("Juni 2023", "Februar 2024") that the next run dropped. Without `--llm`, recall
is 100% everywhere but only about 60% of the flags are names.

**Setup for the LLM check.** `swift-iq2_xs`, the model used above, is the Strata
local server that pi links in `~/.pi/agent/models.json`, so nothing is installed
for this script: it reads the endpoint, API key and output cap from that file and
asks the server that is already running. A machine without that server, or any
Ollama model, uses the Ollama path; install Ollama (see Prerequisites) and pull
the model once:

```bash
ollama pull gemma4:12b
```

Any other Ollama model name works with `--llm`. The script refuses a URL that is
not on this machine, and the gliner2 package's cloud API client is never used, so
transcripts stay local. The Strata model is a reasoning model; the requests ask
for no reasoning, which is what keeps the check fast, and `--llm-think` leaves
reasoning on. On Ollama, `--llm-think` is the only switch: it made a run about
four times slower here without better results.

**No server: the model in this process.** `--llm-device CPU`, `GPU` or `NPU` runs
the model through openvino-genai inside `deid_flag.py`, and `--llm` then names a
directory holding an OpenVINO export instead of a model name. `GPU` is the Intel
iGPU. This is the backend for a machine with neither Strata nor Ollama, and it
removes the whole class of problem the next section is about: an in-process
pipeline cannot be closed to free VRAM, so nothing waits and nothing is skipped.
A missing export or a device this machine does not have is reported at startup
rather than waited for. Pre-converted models need no export step:

```bash
uv run python -c "from huggingface_hub import snapshot_download; print(snapshot_download('OpenVINO/Qwen3-4B-int4-ov'))"
```

```bash
uv run deid_flag.py interview.txt --llm <the printed path> --llm-device GPU
```

It must be a **text-only** export, holding `openvino_model.xml`. Many repos under
[huggingface.co/OpenVINO](https://huggingface.co/OpenVINO) are vision-language
exports (`openvino_language_model.xml` plus vision encoders) that this check
cannot drive; `OpenVINO/Qwen3.5-4B-int4-ov` is one, and the script says so by
name instead of failing obscurely. Compiled models are cached under
`~/.cache/openvino-models`, which turns the first iGPU compile (22 s here) into a
once-per-machine cost. `--llm-think` does not apply: the answer is constrained to
the JSON schema while it is generated, so a reasoning model has nowhere to put
its thoughts.

On the synthetic interview, `--llm-device GPU` with `OpenVINO/Qwen3-4B-int4-ov`
on an Intel Core Ultra 7 255U iGPU, against the same answer key:

| | no `--llm` | `--llm-device GPU`, Qwen3-4B | `--llm swift-iq2_xs` (Strata) |
|---|---|---|---|
| flags | 240 | 148 | 115 |
| of those, real names | 115 (48%) | 113 (76%) | 113 (98%) |
| PERSON mentions | 52/52 | 51/52 | 52/52 |
| LOCATION mentions | 43/43 | 43/43 | 43/43 |
| ORGANIZATION mentions | 38/38 | 37/38 | 36/38 |
| occupations wrongly flagged | 28/47 | 13/47 | none |
| LLM time, 26 calls | — | ~9 min (iGPU) | ~2 min (faster CPU) |

The 4B keeps the same 113 real names as the Strata reference, so recall is a
match, but it clears far fewer false flags: 35 remain against 2. It also loses
two real names the detectors had found, both through category confusion rather
than nameness — "Microsoft Teams" ("name of a software, not a person") and the
nickname "Pesche", which the detectors had mis-categorised as an organization and
the model then judged as one. A larger model is the lever here: `OpenVINO/Qwen3-8B-int4-ov`
is the next step up at 4.88 GB. Note also what has **not** been measured: how this
iGPU compares with this same machine's CPU (`--llm-device CPU`). The ~9 min above
is against a faster CPU running llama.cpp with resident weights, not against this
chip, so it does not show what the iGPU is worth.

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
the weights. `gemma4:12b` through Ollama needs 7.7 GB, and
`OpenVINO/Qwen3-4B-int4-ov` for `--llm-device` 2.29 GB. No Hugging Face token is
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
about 2 min of LLM checking on a CPU-only Windows machine. One LLM call per turn
means the same scaling with interview length.

`--llm-device` holds the weights in this process instead, so they arrive after the
detectors are freed, not alongside them. On the Core Ultra 7 255U iGPU with
`OpenVINO/Qwen3-4B-int4-ov` (2.3 GB of int4 weights, shared system memory), the
synthetic interview's 26 calls took about 9 min, i.e. ~21 s per call, after a 22 s
first compile. Token generation there is capped by memory bandwidth that the iGPU
shares with the CPU, so `--llm-turns` (below) is the lever that helps most: it cuts
how often the ~600-token system prompt is read.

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
XPU branch, so it runs on CPU on the Intel box.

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
# Step 1: Cohere transcript with speaker turns (needs HF_TOKEN, see "Speaker labels")
uv run transcribe.py interview.m4a -e cohere --speakers 2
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
- Check `torch.__version__` ends in `+cu130`; if not, run `uv sync --extra cuda`
- Verify `nvidia-smi` works and reports driver 580 or later
- For `-e cpp`, the pywhispercpp build itself needs CUDA (see
  [NVIDIA (CUDA) support](#nvidia-cuda-support))
- Force CUDA usage: `uv run transcribe.py video.mp4 -d cuda`
- If it still fails, fall back to CPU: `uv run transcribe.py video.mp4 -d cpu`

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
- **Diarization:** pyannote speaker-diarization-community-1, run locally
- **Translation:** Hugging Face Transformers with direct NLLB seq2seq generation
- **NLP processing:** spaCy with language-specific models
- **GPU detection:** `nvidia-smi` for CUDA, `torch.xpu.is_available()` for Intel,
  system architecture check for Metal
- **Known platform split:** the lock file resolves transformers 5.5.4 on Windows
  (`optimum-intel` pins `<5.6`) and 5.14.1 on macOS. Generation behaviour can differ
  between minor versions, so keep fidelity comparisons within one platform until
  this is unified — see section B3 of [mds/OPEN_POINTS.md](mds/OPEN_POINTS.md).
