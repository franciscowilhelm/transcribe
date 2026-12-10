# Benchmarks and measurements

Speed and accuracy measurements, and the harnesses that produced them. Open
questions about them are tracked in [mds/OPEN_POINTS.md](../mds/OPEN_POINTS.md).
Back to the [README](../README.md).

## Speed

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

## Cohere Transcribe 2.0 on Windows/NVIDIA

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
[mds/OPEN_POINTS.md](../mds/OPEN_POINTS.md), F2.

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
fine-tune rather than a Whisper derivative (4.1 GB download); see [Notes on the Cohere
engine](transcription.md#notes-on-the-cohere-engine). The scoring does not normalize numbers, so "3 zu 2" against a reference "drei zu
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
anything. See sections B and G of [mds/OPEN_POINTS.md](../mds/OPEN_POINTS.md).
