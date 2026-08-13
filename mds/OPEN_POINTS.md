# Open Points

Tracked on the `intel-igpu` branch. Context: the pipeline was built on an
Apple M4 with MLX/Metal. It is being brought to a Windows box with an Intel
Core Ultra 7 255U (Arrow Lake-U / Meteor Lake silicon, Xe-LPG iGPU, 4 Xe-cores
/ 64 EUs, no XMX matrix units, ~120 GB/s LPDDR5X shared with the CPU).

Target workload: ~30 h of Swiss German interview audio, in ~1 h sessions
spread over weeks or months, using `Flix-AI/flix-swissgerman-full` only.
**Fidelity is the priority; throughput is not.** The one hard constraint is
that the machine must stay usable while a transcription runs.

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

`benchmark_swissdial.py` scores 16 clips against **2** reference sentences.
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

This is a per-process cost unless the persistent compiler cache is enabled.
Investigate `SYCL_CACHE_PERSISTENT=1` and Intel's `neo_compiler_cache` so the
cost is paid once per machine rather than once per run. Until then, a run's
wall clock is badly misleading and short runs are dominated by compilation.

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
