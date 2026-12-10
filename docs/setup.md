# Setup, platforms and troubleshooting

How to install the project on macOS, Linux and Windows, what each platform runs by
default, GPU-specific notes, and fixes for common problems. Back to the
[README](../README.md).

## System requirements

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

## Defaults by platform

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
[mds/OPEN_POINTS.md](../mds/OPEN_POINTS.md), F2.

Every default can be overridden: `-e cohere2` or `-e cohere` in `transcribe.py`,
`--diarizer nemotron|pyannote`, and `-d auto|cuda|xpu|mps|cpu`.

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
  it). See [Flagging names](review.md#flagging-names-for-de-identification),
  *Setup for the LLM check*.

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
  see section F2 of [mds/OPEN_POINTS.md](../mds/OPEN_POINTS.md).
