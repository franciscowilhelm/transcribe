# Open Points

Last restructured 2026-11-16. Part I holds points that apply on every machine;
Part II holds points tied to one backend.

## Context

- **Platforms.** Apple Silicon (Metal/MPS, M4 Pro 24 GB) and NVIDIA (CUDA,
  RTX 3080 Ti on Windows) are the two platforms being worked on. Intel XPU works
  but is slow and is **parked**; see section G.
- **Corpus.** The interviews are Swiss speakers talking **Standard German**.
  There is no Swiss German dialect in the material. The Swiss German fine-tunes
  are therefore doing ordinary German ASR on accented speech, not
  dialect-to-Standard-German normalization. Consequences are in B1.
- **Production path.** `interview.py` defaults to `-e cohere2 --speakers` on
  the Mac, Linux/NVIDIA and Windows/NVIDIA (Cohere Transcribe 2.0, base model;
  decided 2026-12-08, see I) and to `-e cohere --speakers` where transformers
  5.27 is not installed (`Flurin17/cohere-transcribe-swiss-german`); both
  transcribe once per diarized speaker turn, diarized by Nemotron on the Mac,
  Linux and Windows/NVIDIA and by pyannote elsewhere (decided 2026-11-23 by a
  blind listening test; see [docs/speakers.md](../docs/speakers.md)). `transcribe.py` alone defaults to `-e hf`
  (`Flurin17/whisper-large-v3-turbo-swiss-german`).
- **Model choice** between those two is being made by students reviewing 5-min
  transcripts, not by benchmark WER.
- **Gate.** Most open measurements below need one checked reference transcript
  of real interview audio (5–10 min). None is in the repo yet.

---

# Part I — General (all platforms)

## A. Decoding quality — main work area

State of the code on 2026-11-16, per engine:

| | `hf` (Whisper fine-tune) | `cohere` (production) | `cpp` | `granite` |
|---|---|---|---|---|
| Window cuts | hard 30 s, no overlap | quietest point near each 35 s; per speaker turn with `--speakers` | whisper.cpp's own long-form | hard 240 s |
| Search | greedy | greedy (checkpoint default) | library default | temperature 0 |
| Loop / hallucination guards | none | detection only (A3) | temperature step, log-prob and entropy thresholds | repetition penalty 1.05 |
| Context across windows | none | none | off (`no_context`) | none |

None of A1–A4 has been measured on interview audio. The points were written
for the Whisper path; the Cohere path, which is the one in use, avoids A1 but
has its own gaps (A5, and no recovery in A3).

### A1. Hard 30 s cuts — open for `hf`, mitigated for `cohere`

`hf_transcribe.py:165` (`transcribe_chunks`) and `hf_transcribe.py:347`
(`transcribe_words`) slice the audio into fixed 30 s windows. A cut lands
mid-word about half the time. Over a 1 h interview that is 120 cuts; the
estimate of 150–250 damaged words (~2 % WER) is a guess, not a measurement.

The Cohere path does not have this problem in the same form:
`CohereTranscriber.quiet_chunks` (`cohere_engine.py:57`) cuts at the quietest
point near each 35 s boundary, and with `--speakers` each turn is transcribed
on its own.

The fix proposed earlier, Transformers' sequential long-form decoding, does
not fit: it seeks by the model's predicted timestamp tokens, and these
fine-tunes place them seconds off (the reason word times come from DTW
alignment, `hf_transcribe.py:338`).

Suggested fix: give `hf` the same quiet-point cuts as Cohere, capped at 30 s.
That needs the splitter moved out of the Cohere processor, where it is the
private `_split_audio_chunks_energy` and can disappear in a Transformers
upgrade. `granite_engine.py:88` has the same hard cut at 240 s.

### A2. Greedy decoding — open, untested

`hf_transcribe.py:366` sets `num_beams=1`; `transcribe_chunks` and
`cohere_engine.py:48` inherit greedy from the checkpoints. Beam search has not
been tried on any engine. Its cost on CUDA and MPS is unknown; the earlier
"20–40 % more wall clock" figure was an argument about the Intel iGPU. With
Standard German speech the expected gain is smaller than it was assumed for
dialect. Lower priority than A1 and A3.

### A3. Loop and hallucination guards — detection done for `cohere`, open for `hf`

**Cohere, detection (2026-11-16).** `suspect_reason()` in `cohere_engine.py`
checks every transcribed chunk or speaker turn for three things: decoding that
stopped at the 512-token limit without an end token, a compression ratio above
2.4 (Whisper's default; a repetition loop), and more than 30 characters per
second of audio. Hits are printed as `Warning: check 00:12:03-00:12:38: …` at
the end of the run, written to `metadata.suspect_spans` in the `--speakers`
JSON output, and saved as `<transcript>.suspects.json` next to the transcript.
`transcript_to_docx.py --suspects` sets the stretch in red with a wavy underline
and a Word comment giving the reason. Off by default since 2026-11-25: the
"very short turn" entries from `--speakers` runs gave over 100 marks per
interview.

Checked on the demo interview (CPU): no hits; ordinary chunks sit at
compression ratio ~1.5 and ~12 characters per second; the token-limit check
fires when the limit is forced down to 5.

Still open:

- First real loop seen on 2026-11-23: the demo interview with pyannote turns
  (`compare_setups.py`, mlx-audio 0.6.7 environment) decoded "den Rektor der
  Schweiz" over and over at 2:36–2:54 until the 512-token limit. The detector
  flagged it. The same audio did not loop in earlier runs, so it depends on
  where the span starts and how it is chunked. It came back on 2026-12-08 in
  a per-turn CPU fp32 run of the same demo (see I). The 30 characters-per-second threshold is a guess and
  needs a look at real interviews.
- It cannot catch a wrong guess of plausible length, which is the short-turn
  case in A5 ("werden." came back for a 0.3 s slice of the demo).
- The Word marking was read back with python-docx (runs, comment, and name
  highlights inside a marked stretch) but not yet looked at in Word itself.
- **Recovery** is not attempted. A flagged chunk could be decoded again with a
  repetition penalty or split in two; decide once a real loop has been seen.

**`hf`.** Nothing yet. `suspect_reason()` is engine-independent and could be
called from `transcribe_words`. For recovery there is Whisper's temperature
fallback (`temperature=(0.0, 0.2, …)` with `compression_ratio_threshold` and
`logprob_threshold`); check first that the installed Transformers applies it
to single 30 s windows and not only to long-form input.

Only `cpp` has built-in guards (`transcribe.py:372`).

### A4. Context across windows — structural, not a flag

`condition_on_prev_tokens=False` at `hf_transcribe.py:365` has no effect as
the code stands: every window is a separate `generate()` call, so there is no
previous text to condition on. Context can only come back with a long-form
path (see A1). Conditioning is also the usual source of repetition loops, so
leave it off unless a measurement says otherwise.

### A5. Per-turn transcription on the Cohere path — new, unmeasured

With `--speakers`, each diarized turn is transcribed alone
(`cohere_speaker_words`, `speaker_spans` in `cohere_engine.py:100`). Read from
the code, not measured:

- Short turns ("mhm", "ja"; anything from 0.2 s) are decoded with no
  surrounding speech. Very short inputs are where ASR models tend to invent
  text.
- A diarization boundary inside a word cuts the word. The 0.15 s padding
  reduces this but does not remove it.
- During overlapping speech the span belongs to one speaker, but the audio
  holds both voices.

Compare a `--speakers` transcript against the same recording without
`--speakers` once a reference exists.

### Suggested order

1. Checked reference transcript (the gate).
2. A3: detection and Word marking are in for `cohere`; watch for the first
   real hit and judge the thresholds on it.
3. A1 for `hf`, if `hf` stays in the running after the student review.
4. A5 comparison, then A2.

## B. Evaluation

### B1. What the corpus language changes — open

- It is unknown whether the Swiss German fine-tunes help or hurt on Standard
  German with a Swiss accent, compared with the base models
  (`openai/whisper-large-v3`, base Cohere Transcribe). Worth one comparison on
  the reference recording.
- The fine-tunes were trained to rewrite dialect. On the SwissDial pilot they
  paraphrased (`welche` → `die`). For a verbatim interview transcript in
  Standard German that is an error, not normalization. Ask the students to
  watch for it.
- References are now verbatim, so WER against them is meaningful once B2 is
  done.

### B2. WER needs a text normalizer — open

`benchmark_swissdial.py` lowercases and strips punctuation only. Numbers are
scored as errors (`achtzig` vs `80`), and `ß` vs `ss` will be once references
come from Swiss writers. Add number and `ß` folding before quoting a WER.

### B3. SwissDial is a regression check only

75 read sentences in dialect (`tests/swiss-dial-samples/manifest.csv`, 8
dialects). It differs from the corpus twice over: read instead of spontaneous
speech, and dialect instead of Standard German. Use it to catch breakage, not
to rank models or predict interview accuracy. If it is reported at all, report
per dialect: Bern clips were near perfect in the pilot while several Aargau
clips degraded badly.

### B4. `fidelity_check.py` covers only CPU and XPU

Its configurations are `cpu-fp32`, `xpu-fp32`, `xpu-fp16`, and it defaults to
the Flix checkpoint. The precision in use on the two active platforms has
never been compared against fp32 (see E1 and F1). Adding `cuda-bf16` and
`mps-fp16` configurations is a small change.

## C. Audio preprocessing — not started, deferred

Every engine gets the raw file, decoded and resampled to 16 kHz mono by
ffmpeg. Candidates: noise reduction (DeepFilterNet, ffmpeg `afftdn`/`arnndn`),
loudness normalization (`loudnorm`), a high-pass filter, and voice activity
detection to skip silences.

Whisper-family models are trained on noisy audio, and enhancement can add
artefacts that raise WER. Decide by measurement only: the same interview raw
and preprocessed, with and without `--speakers` (diarization may react
differently), against the reference transcript.

## D. De-identification LLM

Done on 2026-11-16: `interview.py` offers the first of `swift-iq2_xs` (Strata)
and the Unsloth Studio model (`http://127.0.0.1:8888/v1`; first
`unsloth/gemma-4-12B-it-qat-GGUF`, since E2 the Nemotron E4B) listed in `~/.pi/agent/models.json`, with Ollama
`gemma4:12b` as the suggestion when neither is listed. `deid_llm.py` resolves
`apiKey` as pi does. Results are in [docs/review.md](../docs/review.md). The open follow-up is
Mac-specific; see E2.

## H. Making the repo public

Git history was rewritten on 2026-12-07 to scrub content that should not go
public. A force-push does not delete the old commits on GitHub (it still serves
them to anyone with their SHA), so on 2026-12-10 the repository was deleted and
created again from the cleaned history (`main` and the `archive/intel-igpu` tag),
then made public. Before that, the whole history was checked for tokens and keys,
personal paths and e-mail addresses, and author metadata in the Word files.

Still to do: **re-clone every other copy** (the Windows/NVIDIA and Linux
machines) rather than pulling into it. A push from an old copy that still holds
pre-rewrite branches would put the scrubbed history back.

## I. Cohere Transcribe 2.0 — Mac and Linux default since 2026-12-08

`CohereLabs/cohere-transcribe-2.0` (2B, Apache 2.0, German among 14 languages)
was tried against the production fine-tune on the Mac. No Swiss German
fine-tune of it exists yet. It needs transformers with `cohere_asr_v2` (git main
5.28.0.dev0, which the project pins on darwin, or the 5.27.0 release on Linux),
so the first Mac experiments ran in a separate throwaway venv with
`transcript_mode="verbatim"` (the default) and `language="de"`.

WER after lowercasing, stripping punctuation and folding `ß`:

| | Demo, whole file | Demo, per speaker turn | SwissDial, 79 clips |
|---|---|---|---|
| v1 Swiss fine-tune (`Flurin17/…`) | 40.7 % | 104.5 % (loop) | 30.8 % |
| 2.0 base, verbatim | 56.8 % (dropped text) | **34.3 %** | **30.2 %** |

Demo = `demo/interview_demo.m4a` against the fixture lines it was synthesized
from; per turn = the four turns of `demo/interview_demo_transcript.txt`, as
`--speakers` does. SwissDial = against the high-German references; 2.0 is
better on AG, LU, ZH and worse on BS, GR, VS. Speed on MPS is on par
(demo 5.6 s vs 6.2 s).

Observations:

- **Whole-file decoding drops a speaker.** The processor cuts at quiet points
  near 35 s; when a chunk holds two voices, 2.0 transcribed only one (chunk
  1 returned the interviewer's question and nothing of the answer). Per turn
  everything came back, including a 100 s turn chunked internally. Use 2.0
  only after diarization, never on the whole recording.
- **No loop where v1 looped.** v1 per turn on CPU fp32 repeated "den Rektor
  der Schweiz" / "den Reut" to the token limit, the A3 loop again; 2.0 did not.
- **Names remain hard** ("BBZ Sittel" for Seetal, "Ritschenbergstraße"); the
  robotic `say` voice exaggerates this.
- **Word timestamps (10 ms boundary head).** `generate(...,
  return_alignment_logits=True)` then `processor.align_word_timestamps(...)`;
  needs `torchaudio`. With `HF_HUB_OFFLINE=1` the `alignment_tokenizer/`
  subfolder fails to load and transformers **silently falls back to the main
  tokenizer** (different vocabulary: 14,716 vs 16,384), which gives wrong
  times. Load it explicitly:
  `processor.alignment_tokenizer = AutoTokenizer.from_pretrained(<snapshot>/alignment_tokenizer)`.
  With that, each turn's first/last word lies within 0.25 s of the diarized
  turn edges, and correctly recognized words get the same times as the
  force-aligned reference. Absolute accuracy is unmeasured (no reference word
  times; Cohere evaluated timing on English, French, Dutch only). If they hold
  up, they would replace `spread_words` estimates and allow forced alignment
  of corrected transcripts.

**Wired in (Mac, Linux and Windows).** `-e cohere2` in `transcribe.py` and
"Cohere 2.0" in the `interview.py` wizard:
`Cohere2Transcriber` in `cohere_engine.py`, verbatim, bf16 on MPS and CUDA, same
quiet-point chunks and suspect checks as `cohere`, word times from the aligner
(`timed_words`; untimed words are spread over their gap). It prints a note when
run without `--speakers`. `pyproject.toml` pins transformers to git commit
`4d3c8dc` on darwin only and overrides gliner's `<5.23` cap there; name
flagging gave the same 53 flags on the demo as before. Linux and Windows both
resolve 5.27.0, which carries `cohere_asr_v2` and `nemotron3_diarization`. On
Linux/NVIDIA, `-e cohere2 --speakers` took 8.2 s for the 166 s demo after the
caches were warm (21.4x real time). On Windows/NVIDIA (2026-12-10) the same
command took 16.5 s (10.6x), of which ~10 s is process startup — model load
6 s, first Nemotron call 3 s — and 6.1 s actual transcription
(27x real time). Windows gets torchaudio from `uv sync --extra cuda`, so a plain
`uv sync` there still means Cohere 1 + no alignment.

**Decision (2026-12-08).** Spot-checked with `compare_transcripts.py` on three
real interviews (Cohere 1 raw, Cohere 1 corrected, Cohere 2 raw), 2.0 is
clearly better. It also caught at least one Cohere 1 error the correction had
missed. Its remaining errors are Swiss pronunciations a Standard German
speaker would not use (e.g. *ch*). It may do worse on thicker accents than
these three. It is now the `interview.py` default on the Mac; switch to a
Swiss German fine-tune of 2.0 once one is published.

`compare_transcripts.py CORRECTED COHERE1 COHERE2` writes the local HTML
report used for this: every passage where the three differ, grouped by what
the difference suggests (e.g. "Cohere 2 differs, the correction kept Cohere
1": a Cohere 2 error or a missed Cohere 1 error), with estimated times for
listening. Prefer it to WER, since the corrected references were made from
Cohere 1 output.

**Still open.** Before merging to `main`, replace the git pin with the first
transformers release that carries `cohere_asr_v2`, and check that gliner still
loads. gliner does load on 5.27.0 (checked 2026-12-10 on Windows), so that half
is settled.

---

# Part II — Platform-specific

## E. Metal / Apple Silicon (active)

### E1. fp16 against bf16 checkpoints — unmeasured on MPS

`select_device()` uses fp16 on MPS. The Cohere and Flix checkpoints are
published in bf16, and fp16 has less exponent range. The only check so far ran
on XPU (12 short clips, no divergence; see G). Nothing has been measured on
MPS, and nothing on long recordings. Needs B4.

### E2. A smaller LLM for the 24 GB Mac — to do

With Unsloth Studio holding Gemma 4 12B, memory is under strain during the
check. **Set up 2026-11-16, not yet tested:** `unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF:UD-Q4_K_XL`
is in `models.json` and is now the Mac default in `LOCAL_MODELS`
(`interview.py`); Gemma is no longer offered but still works with `--llm`. The
requests use NVIDIA's recommended sampling for this model (`temperature 1.0`,
`top_p 0.95`, `MODEL_SAMPLING` in `deid_llm.py`); other models stay at
`temperature 0`. Verdicts at temperature 1 can differ between runs, so repeat the
test run once to see how much.

Still to do: run it on the synthetic interview with `--key` and compare with the
12B baseline (117 flags, 114 real names, persons and places 100 %, organizations
37/38, 4.5 min in total), and note Studio's memory with the model loaded. If it
falls short, put Gemma back first in `LOCAL_MODELS`.

### E3. Notes

- `granite` runs only here (mlx-audio).
- The Mac's Hugging Face cache holds only
  `Flurin17/cohere-transcribe-swiss-german` for transcription. Anything that
  loads the Whisper checkpoints (`-e hf`, `benchmark_swissdial.py`) downloads
  them again on first use.

## F. CUDA / NVIDIA (active)

### F1. Precision — no open question on RTX 30xx and newer

bf16 is the default where the GPU supports it, which is the checkpoints' own
precision. Older cards fall back to fp16 and share E1.

### F2. Transformers version differs between macOS and Linux/Windows — narrowed

`uv.lock` resolves transformers 5.27.0 on linux **and win32**, and the pinned git
build (5.28.0.dev0) on darwin. Generation behaviour can differ between those two
versions, so transcripts from macOS and from Linux/Windows are not strictly
comparable.

Until 2026-12-10 win32 resolved 5.5.4 because of the unused `openvino`,
`openvino-genai` and `optimum-intel` dependencies (no Python file ever imported
them; optimum-intel pins transformers `<5.6`). They are gone from
`pyproject.toml`, and the lock now carries a single 5.27.0 entry for linux and
win32. Checked on the Windows box: `cohere2` + Nemotron give the same four turns
and two speakers as the Mac and Linux runs on the demo, and the pytest suite
passes (140 tests).

Diarization agrees across implementations. Comparing the Windows
Transformers/CUDA run (`benchmarks/cohere2-demo-windows.json`) against the Mac
MLX run of the same demo (`benchmarks/nemotron-demo-mac-mlx.json`, diarization
only; pulled out of the gitignored `ba_testing/` run): 23 intervals each, the
same 23 speaker labels, and no boundary off by more than 10 ms. So the turn
edges that `--speakers` transcribes along are not the source of any platform
difference.

**Open: 351 words on Windows against 349 on Linux** for that same demo. The
turns are identical, so it is generation that moved. Precision is enough to do
that: decoding the identical turns on the Windows box in fp16 instead of bf16
(by constructing `Cohere2Transcriber` directly; the CLI has no precision flag)
gave 350 words and about 20 different words (`Service Techniker` → `zur
Visitechnika`, `Jessig` → `gesicht`). Windows runs torch 2.14.1 and Linux
2.11.0, whose bf16 matmuls need not reduce in the same order; that is the
suspicion, not a measurement. To settle it: run
`transcribe.py demo/interview_demo.m4a -e cohere2 --speakers 2 -d cuda -f json`
on Linux and diff the `words` lists against
`benchmarks/cohere2-demo-windows.json` (same demo, written by the Windows run
above).

Since 2026-12-10 the lock gives every platform torch 2.15.0 and torchaudio
2.11.1 (PyPI on macOS and Linux, the cu132 index on Windows, so Linux and Windows
share CUDA 13.2). That removes the torch difference: rerun the demo on Linux and
Windows and compare the `words` lists. If they still differ, the cause is not the
torch release.

The Mac measured what the torch release alone does (same machine, same
transformers build, same Nemotron turns; MLX does not use torch). On CPU in fp32
the demo transcript of torch 2.11.0 and 2.15.0 was identical (241 words without
`--speakers`). On MPS in bf16, with `--speakers 2`, 9 word spans changed: 350
words on 2.11.0, 349 on 2.15.0. Every change is at a name or word that the
synthetic voice garbles anyway (`Landwart`/`Landword` for "Landwirt",
`gesicht`/`Jessigd`); against the script it reads, 2.11.0 got one more right
("zu verwechseln", where 2.15.0 wrote `zuverwächt soll`), and neither run got the
other spots right. So bf16 decoding on a GPU moves with the torch release by
itself, at the level seen between Mac (350), Linux (349) and Windows (351).
Bit-identical transcripts across machines are not to be expected; the same torch
everywhere only removes one source of difference. Whether such changes cost
accuracy on real interviews is not measured.

Remaining: move the Mac from the git pin to a release once gliner accepts it,
and compare a transcript across the two transformers versions before trusting
fidelity numbers across platforms.

### F3. Notes

- A `uv sync` or `uv run` without `--extra cuda` reinstalls CPU-only torch on
  Windows and removes torchaudio (so `cohere2` disappears from the wizard).
  `warn_if_cuda_torch_missing()` reports the torch half.
  On Linux the PyPI wheel already carries CUDA 13.2, so a plain `uv sync` is enough.
- The PyPI `pywhispercpp` wheels have no CUDA, so `-e cpp` runs on CPU on
  Windows unless it is built from source. Machine-wide `GGML_CUDA=1` and
  `UV_NO_BINARY_PACKAGE=pywhispercpp` (the whisper.cpp recipe in `docs/setup.md`) make
  every later `uv sync` try to rebuild it, which fails outside a Visual Studio
  developer shell. Cleared on the Windows box on 2026-12-10; the prebuilt CPU
  wheel is in place and `uv sync --extra cuda` now checks out clean.
- Nemotron 3 Diarization runs through Transformers on Linux/Windows
  (`run_nemotron_transformers`) and through MLX on the Mac. First Linux run,
  RTX 3080 Ti, demo interview (166 s): 349 words in 8.2 s after the models were
  cached, 21.4x real time, and two runs were identical. The GLiNER/spaCy flags
  were byte-identical to the Mac reference run, apart from the filename.
- Windows/NVIDIA, first run 2026-12-10 (torch 2.14.1+cu130, transformers 5.27.0,
  torchaudio 2.11.0+cu130): the same demo gives 351 words in 16.5 s wall clock,
  with 6.1 s of transcription and ~10 s of startup (6 s to load Cohere 2.0 from
  disk, 3 s for the first Nemotron call). Nemotron warm takes 1.1 s. The
  transcript has the same four turns and two speakers as Mac and Linux. Name
  flagging loads and flags the same kinds of names. `-e cohere --speakers 2
  --diarizer pyannote` reproduces the documented 2:36–2:54 loop.
- Defaults are capability-based (`capabilities.py`), not platform-based:
  `cohere2` when transformers has `cohere_asr_v2` **and** torchaudio is
  installed, and `nemotron` when MLX is installed or transformers has
  `nemotron3_diarization`. On Windows that means the `cuda` extra is what turns
  the defaults on.

## G. Intel XPU (parked)

Xe-LPG iGPU (Core Ultra 7 255U). Works through `torch.xpu` for the `hf` and
`cohere` engines. Not being worked on because it is slow next to CUDA and
Metal. Setup is in [docs/setup.md](../docs/setup.md) ("Intel Xe iGPU (XPU)
support"), measurements in [docs/benchmarks.md](../docs/benchmarks.md) ("Fidelity
checking").

Decisions that stand:

- **fp32 is the XPU default.** The iGPU has no bf16. fp32 measured faster than
  fp16 (5.66 s vs 7.07 s per padded 30 s window; CPU fp32 12.42 s).
- **Persistent kernel cache** (`xpu_runtime.py`): first window 1112 s cold,
  12 s warm, for 1.2 GB on disk.
- **`load_speech_model()`** stages the checkpoint in bf16 and widens on the
  device: peak process memory 12.48 → 7.21 GB. `device_map="xpu"` fails on a
  per-allocation limit.
- **INT8 and OpenVINO** were dropped; the leftover dependencies were removed on
  2026-12-10 (see F2). Nemotron through Transformers uses fp32 on XPU.

Unresolved, only relevant if XPU work resumes:

- fp16 matched CPU fp32 word for word on 12 SwissDial clips
  (`benchmarks/fidelity-swissdial-pilot.json`). That shows no gross breakage;
  it says nothing about long recordings or beam search.
- The fp32-faster-than-fp16 ordering came from one process under memory
  pressure. Re-measure with the process isolation now in `fidelity_check.py`.
- `transcribe.py` imports `diarization` (which imports `torch`) before
  `hf_transcribe` (which imports `xpu_runtime`). `xpu_runtime` says it must
  precede `torch`, so the kernel cache may not apply on the main entry point.
  Unverified.
- `benchmark_swissdial.py` and `translate.py` have no XPU path.
