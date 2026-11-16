# Open Points

Tracked on the `intel-igpu` branch. Context: the pipeline was built on an
Apple M4 with MLX/Metal. It is being brought to a Windows box with an Intel
Core Ultra 7 255U (Arrow Lake-U / Meteor Lake silicon, Xe-LPG iGPU, 4 Xe-cores
/ 64 EUs, no XMX matrix units, ~120 GB/s LPDDR5X shared with the CPU).

Target workload: ~30 h of interview audio, in ~1 h sessions spread over weeks
or months, using `Flix-AI/flix-swissgerman-full` only.
**Fidelity is the priority; throughput is not.** The one hard constraint is
that the machine must stay usable while a transcription runs.

**Corpus language is not yet settled.** It is undecided whether the recordings
will contain Swiss German dialect at all, or only Standard German spoken with
a Swiss accent. This materially affects how the model should be evaluated — a
Swiss-German fine-tune is doing dialect-to-Standard-German normalization in
the first case and ordinary German ASR in the second — and it affects whether
Flix remains the right choice. Revisit once the first real interviews exist.

---

## Status

**Decided:** `xpu-fp32` is the default. It was the fastest configuration
measured (5.66 s per 30 s window, ~11 min per hour of audio), it keeps the CPU
free, and it avoids the fp16 precision question against a bf16 checkpoint
entirely. `select_device()` therefore defaults XPU to fp32 rather than fp16.

**Decided:** persistent GPU kernel caching is enabled (`xpu_runtime.py`),
trading a few GB of disk for eliminating the per-process kernel compilation
cost. See D3.

**Deferred to the first ground-truthed interview (5–10 min with a reference
transcript):** everything in sections A and B below, plus D4 and D5. None of
it can be resolved on read-sentence clips of 2–6 s. That single recording is
the gate for: the 30 s boundary damage (A1), whether beam search helps (A2),
whether fp16 diverges under long-form decoding (B1), and what WER means once a
text normalizer exists (D4).

---

## A. Fidelity — decoding quality

These are independent of the hardware backend and are, together, a larger
accuracy lever than the choice of iGPU runtime. Worth fixing on any path.

### A1. Hard 30 s chunk boundaries with no overlap — highest priority

`hf_transcribe.py:84` slices audio into fixed 30 s windows:

```python
for index, start in enumerate(range(0, len(audio), chunk_size), start=1):
    chunk = audio[start : start + chunk_size]
```

There is no stride, overlap, or boundary reconciliation. Each cut lands
mid-word roughly half the time, damaging a word or two on each side.

A 1 h interview crosses **120 such boundaries**. Rough estimate: 150–250
damaged words per hour against ~9,000 spoken words, i.e. a ~2 % WER floor
imposed by the chunking alone — larger than any plausible fp16-vs-fp32 effect.

Fix: use Transformers' long-form path — either sequential long-form decoding,
or chunked decoding with `chunk_length_s` plus a proper stride so overlapping
regions are merged rather than cut. `diarized_transcribe.py:289` has the same
pattern and needs the same treatment.

### A2. Greedy decoding

`diarized_transcribe.py:309` sets `num_beams=1` explicitly;
`hf_transcribe.py:99` inherits Whisper's greedy default. Beam search is
typically a 5–15 % relative WER improvement on difficult audio, and Swiss
German dialect qualifies.

Note this is unusually cheap on this hardware: decoding is bandwidth-bound
(~800 MB of decoder weights read per step), and multiple beams reuse the same
weight read. Expect `num_beams=5` to cost roughly 20–40 % more wall clock, not
400 %. Verify rather than assume.

### A3. No temperature fallback or hallucination guards

The standard OpenAI fallback loop — `temperature=(0.0, 0.2, ..., 1.0)` gated on
`compression_ratio_threshold` and `logprob_threshold` — is absent everywhere.
This is what recovers from repetition loops and hallucinated runs. On 1 h
interviews an unrecovered loop can consume a large span of transcript.

### A4. `condition_on_prev_tokens=False`

Set at `diarized_transcribe.py:306`. Discards cross-window context. It pairs
with A1: independent windows are what make batching free, but they also cost
context. Decide deliberately once A1 is resolved, and measure the trade.

---

## B. Fidelity — numerics

### B1. bf16 → fp16 on the iGPU (the measurement in progress)

`Flix-AI/flix-swissgerman-full` is a full fine-tune of whisper-large-v3 —
32 encoder layers, 32 decoder layers, `d_model` 1280, 1.55 B params, trained
and published in **bf16** (per its `config.json`).

The absence of bf16 on this iGPU is now **confirmed on hardware**, not
inferred:

```
torch.xpu.get_device_properties(0).has_bfloat16_conversions : False
OpenVINO GPU OPTIMIZATION_CAPABILITIES : ['FP32', 'BIN', 'FP16', 'INT8', ...]
```

Neither runtime offers bf16. The checkpoint's native precision is therefore
unavailable on the iGPU, and the choice is fp16 or fp32.

fp16 has substantially less exponent range than bf16, and whisper-large-v3 has
known activation outliers. This usually survives, but "usually" is not
sufficient for irreplaceable interview material.

### B1a. fp32 on the iGPU may make B1 moot

Both runtimes advertise FP32 on the GPU, and the device reports **16.40 GiB**
addressable. fp32 large-v3 is ~6.2 GB of weights, which fits with room to
spare.

fp32 on the iGPU would give numerics equivalent to the CPU reference (modulo
reduction order) while still keeping the CPU free — the only actual constraint
on this workload. It costs roughly 2× the decode bandwidth of fp16, so
expect something near RTF 0.6 rather than 0.33, i.e. ~35 min for a 1 h
interview. Given that throughput is not a priority, this may simply be the
right answer.

Evaluate it alongside fp16 rather than assuming fp16 is the target.

### B1c. Pilot result — fp16 shows no divergence (provisional)

12 SwissDial clips, `benchmarks/fidelity-swissdial-pilot.json`:

| config | drift from cpu-fp32 | identical clips |
|---|---|---|
| xpu-fp32 | 0 edits / 130 words | 12/12 |
| xpu-fp16 | 0 edits / 130 words | 12/12 |

Both iGPU configurations reproduced the CPU fp32 transcript **word for word**.
The feared fp16 overflow did not materialise.

Treat as provisional, for three reasons:

1. Greedy decoding is discrete. Small numeric perturbations frequently fail to
   flip an argmax, so identical output demonstrates the absence of gross
   breakage rather than numeric equivalence. Beam search (A2) may be more
   sensitive.
2. The clips are 2–6 s of read speech. Nothing crosses a 30 s boundary and
   there is no long-form decoding, so errors have no opportunity to compound
   across windows as they would over 120 windows of a 1 h interview.
3. n = 12.

Re-confirm on real interview audio before this is closed.

### B1b. Measurement plan

Transcribe real interview audio on **CPU fp32**, treat that as the reference,
and measure divergence of **XPU fp32**, **XPU fp16**, and **OpenVINO GPU
fp16** against it. Comparing accelerated output to fp32 output is far more
sensitive than comparing either to a short reference transcript.

Outcome determines the path:
- XPU fp32 matches CPU fp32 → use it; fidelity question closed.
- fp16 also matches → use fp16 for the extra speed, but only if it genuinely
  matches.
- Systematic divergence on both → fall back to CPU fp32 at reduced thread
  count and below-normal priority (~RTF 1.0, so ~1 h compute per 1 h
  interview, machine stays usable). Acceptable given the timeline.

### B2. INT8 weight compression — deliberately dropped

INT8 (`--weight-format int8`) roughly halves decoder bandwidth and would be
the main throughput lever. It is **out of scope** because throughput is not a
constraint here and it costs fidelity. Revisit only if the timeline changes.

### B3. Transformers version divergence across platforms

The current lock resolves **transformers 5.5.4 on win32** but **5.14.1 on
darwin**, because `optimum-intel 2.1.0` pins `transformers<5.6`. Generation
behaviour can differ between minor versions, which would confound any
Mac-vs-Windows fidelity comparison. Either pin both platforms to the same
version, or make sure comparisons are always within one platform.

---

## C. Portability blockers

### C1. `select_device()` has no `xpu` branch

`hf_transcribe.py:21` hard-rejects anything outside cpu/cuda/mps. It is
imported by `diarized_transcribe.py`, `benchmark_swissdial.py`, and
`translate.py`, so it gates the whole Windows path.

### C2. `benchmark_swissdial.py` refuses to run without MPS/CUDA

`benchmark_swissdial.py:69` errors out otherwise. This is the existing WER
harness and the natural place to host the fidelity comparison, so it needs an
xpu/openvino branch.

### C3. `pyproject.toml` changes made on this branch

- `mlx-audio` gated to `sys_platform == 'darwin'` (it is Apple-silicon only
  and blocked resolution on Windows entirely).
- `requires-python` capped at `<3.14`: torch+xpu has no 3.14-compatible
  triton-xpu on Windows. Matches the existing `.python-version` pin of 3.13.
- `[tool.uv] environments` restricted to darwin + win32, and
  `override-dependencies` confining `triton-xpu` / `pytorch-triton-xpu` to
  Linux. torch+xpu publishes an unconditional triton requirement that only has
  Linux wheels, and uv treats `sys_platform` and `platform_system` as
  independent markers, so it could not otherwise solve the win32 split.

These should be reviewed before merging back, to confirm the Mac path is
unaffected.

---

## D. Methodology

### D1. The SwissDial eval set is too small for fine distinctions

> **Update:** the benchmark now reads `tests/swiss-dial-samples/manifest.csv`,
> 75 clips with Standard German references, and includes Flurin and Cohere.

Originally, `benchmark_swissdial.py` scored 16 clips against **2** reference sentences.
That is adequate for catching gross breakage but cannot resolve differences of
a few percent WER. Model-vs-model rankings from it (flix > apex > vanilla)
should be treated as directional.

For numeric-precision work, prefer divergence against a same-model fp32
reference on real audio, as described in B1.

### D2. First measurements — the estimates were pessimistic and mis-ordered

Measured on 12 SwissDial clips, per padded 30 s window:

| config | steady/window | RTF | vs realtime | est. per 1 h | 1st window |
|---|---|---|---|---|---|
| cpu-fp32 | 12.42 s | 0.414 | 2.4× | ~25 min | 10.5 s |
| xpu-fp32 | 5.66 s | 0.189 | 5.3× | ~11 min | **1524 s** |
| xpu-fp16 | 7.07 s | 0.236 | 4.2× | ~14 min | **325 s** |

Two things the bandwidth model got wrong:

- Every configuration is **faster** than predicted (fp16 was estimated at RTF
  0.33 and fp32 at ~0.6).
- **fp32 beat fp16**, which the model says should be impossible — fp32 moves
  twice the weight bytes per token. Xe-LPG has no XMX, so fp16 buys no matmul
  throughput and may only add conversion overhead; oneDNN kernel selection
  probably differs too. The fp16 run also executed last in a single process
  holding ~15 GB, so memory pressure is a confound. Re-measure with the
  process isolation now in `fidelity_check.py` before trusting the ordering.

### D3. First-window GPU kernel compilation is severe and cacheable

The first inference on XPU pays one-off SYCL/oneDNN kernel compilation:
**1524 s for fp32** and 325 s for fp16 — 25 minutes before the first fp32
transcript appeared. Steady state afterwards is 5–7 s per window.

**Addressed.** `xpu_runtime.py` sets `SYCL_CACHE_PERSISTENT` /
`SYCL_CACHE_DIR` and Intel's `NEO_CACHE_PERSISTENT` / `NEO_CACHE_DIR` /
`NEO_CACHE_MAX_SIZE` (4 GB) before torch loads, moving the cost to once per
machine. The cache lives in `~/.cache/intel-gpu-kernels`; override with
`TRANSCRIBE_GPU_CACHE_DIR`.

The module must be imported **before** `torch`, since the SYCL runtime and
Level Zero driver read these variables at initialisation. Entry points that
import torch without importing `xpu_runtime` first will silently pay the full
compilation cost — currently wired into `hf_transcribe.py` and
`fidelity_check.py` only. `transcribe.py` and `translate.py` still need it.

Measured, same 3 clips, `xpu-fp32`:

| run | first window | steady windows | cache |
|---|---|---|---|
| cold | 1112.4 s | 4.6 s, 5.8 s | 0 → 1225.6 MB |
| warm | 12.0 s | 4.5 s, 6.5 s | 1225.6 MB, unchanged |

A 93× reduction on the first window, for 1.2 GB on disk — less than the "few
GB" budgeted. The cache did not grow on the second run, confirming reuse.

Note this also means a run's wall clock is misleading on a cold cache, and
short runs are dominated by compilation.

### D6. Peak memory — the staging copy, not the compiler

Loading the model, not compiling kernels, dominates peak memory. The warm run
peaked as high as the cold one, which ruled out the compiler as the cause.

Isolated load measurements for whisper-large-v3 at fp32 on XPU:

| strategy | peak process | outcome |
|---|---|---|
| `from_pretrained(dtype=fp32).to("xpu")` | 12.48 GB | works |
| `from_pretrained(device_map="xpu")` | — | **fails** |
| load bf16 → `.to("xpu")` → `.float()` | **7.21 GB** | works |

Asking for fp32 up front upcasts on the CPU, so a full-width CPU copy and the
device copy are live simultaneously. Staging in the checkpoint's native bf16
and widening on the device avoids that; bf16 widens to fp32 exactly, so the
result is bit-identical (verified: transcripts unchanged).

`device_map="xpu"` — the idiomatic fix — fails on this iGPU with an XPU OOM
while attempting a single 5.75 GiB allocation, despite 16.17 GiB free. That is
a Level Zero per-allocation ceiling, not a capacity problem.

Implemented as `load_speech_model()` in `hf_transcribe.py`. End-to-end effect
on a 3-clip run: peak process memory 15.62 → 9.94 GB, lowest free RAM
2.76 → 8.22 GB.

### D4. Ground-truth WER needs a text normalizer before it means anything

The pilot reports 25.19 % WER against `transcripts_high_german`, identical
across all three configurations. Inspection shows the figure mixes three very
different things:

- **Normalization artifacts, not errors.** `achtzig` → `80`. The model emits
  digits; the reference spells numbers out. Every such case is scored as an
  error.
- **Harmless paraphrase.** `welche` → `die`.
- **Genuine recognition failures.** `mehr Geduld haben` → `mega toll sein`;
  `die besten Kuchen` → `Bistro-Küchen`.

Add number/punctuation normalization before quoting any WER figure.

Also visible: strong dialect variance. The Bern (`be_*`) clips were near
perfect while several Aargau (`ag_*`) clips degraded badly. The manifest has
dialect labels, so WER should be reported per dialect — that is far more
actionable than a single pooled number.

### D5. SwissDial clips are read sentences, not interview speech

The corpus is read prompts. Spontaneous interview speech has disfluencies,
overlap, varied distance from the microphone and background noise. Use it for
regression checks, not for predicting interview accuracy.

---

## E. Audio preprocessing — to do, not started

There is no processing of the original recording yet: every engine gets the
raw file, only decoded and resampled to 16 kHz mono by ffmpeg. Candidates:

- noise reduction / speech enhancement (e.g. DeepFilterNet, ffmpeg `afftdn`/`arnndn`)
- loudness normalization (ffmpeg `loudnorm`), useful when one speaker is far
  from the microphone
- high-pass filtering of rumble and handling noise
- voice activity detection to skip long silences

Open whether any of this helps. Whisper-family models are trained on noisy
audio, and enhancement can introduce artefacts that raise WER rather than
lower it. Decide only after measuring: run the same interview raw and
preprocessed through `transcribe.py` (and `--speakers`, since diarization may
react differently) and compare against a checked reference transcript.
Depends on the checked ground-truth transcripts (see D4/D5).

---

## F. LLM backend — move from Ollama to the Unsloth Gemma (done 2026-11-16)

Noted 2026-11-13. On the Mac, the Ollama models (`gemma4:12b`, `qwen3.5:4b`)
were removed to free disk space. Gemma 4 12B now exists only as the Hugging Face
`unsloth/gemma-4-12B-it-qat-GGUF` (QAT, smart Q4_0), served by Unsloth Studio
at `http://127.0.0.1:8888/v1` and listed in `~/.pi/agent/models.json`.

Resolved:

- `interview.py` offers the first of `swift-iq2_xs` (Strata) and
  `unsloth/gemma-4-12B-it-qat-GGUF` that `models.json` lists; `gemma4:12b`
  remains the suggestion when neither is listed (Ollama path).
- `deid_llm.py` resolves the `apiKey` as pi does (`!command`, environment
  variable name, or literal). The Unsloth entry uses `!command`; the script had
  sent the command text as the key and got HTTP 401.
- Unsloth Studio accepts `reasoning_effort: "none"` and the `json_schema`
  response format.
- Synthetic interview with `--key`: 117 flags, 114 real names (not in key:
  "Jürg", "PH", "See"); persons and places 100%, organizations 37/38 (missed
  "Schulrat"); no dates or occupations flagged. Ollama `gemma4:12b` had 113 real
  names of 117 and 36/38 organizations. 4.5 min in total on the M4 Pro.
- README setup, results and timing updated.

Also removed from the Mac's Hugging Face cache on the same day:
`Flix-AI/flix-swissgerman-full`, `Flurin17/whisper-large-v3-turbo-swiss-german`
and `openai/whisper-large-v3`. Only `Flurin17/cohere-transcribe-swiss-german`
is kept for transcription. Anything that loads the others (e.g.
`benchmark_swissdial.py`) will re-download them on first use.

## G. A smaller LLM for the Mac (to do)

Noted 2026-11-16. With Unsloth Studio holding Gemma 4 12B, memory on the 24 GB
M4 Pro is under strain during the check. Try a smaller model in Studio, add it
to `models.json` and `LOCAL_MODELS` in `interview.py`, and compare it on the
synthetic interview with `--key` against the 12B result above (114 real names of
117 flags, organizations 37/38) before switching the default.
