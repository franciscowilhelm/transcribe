# Transcription

The transcription engines of `transcribe.py`, their options and caveats, plus the
smaller text tools (sentence formatting, translation). Back to the
[README](../README.md).

## Engines

### Cohere Transcribe 2.0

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
Details and measurements are in [mds/OPEN_POINTS.md](../mds/OPEN_POINTS.md), section I;
`compare_transcripts.py` makes the spot-check report.

### Cohere Transcribe 1, Swiss German fine-tune

[`Flurin17/cohere-transcribe-swiss-german`](https://huggingface.co/Flurin17/cohere-transcribe-swiss-german)
is a fine-tune of Cohere Transcribe that writes Swiss German speech as Standard German
text (`-e cohere`). It is not a Whisper model. With speaker labels, every speaker turn
is transcribed on its own, so turn boundaries come from the diarizer. Without them, the
audio is cut at the quietest point near every 35 s instead of in fixed 30 s windows.
Runaway decoding (repetition loops, implausibly dense text) is detected, listed at the
end of the run, and can be marked in the Word document. The weights are a 4.1 GB
download, licensed CC BY-NC 4.0 (non-commercial). See
[Notes on the Cohere engine](#notes-on-the-cohere-engine).

## Options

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
# Label speakers: a fixed count, or auto to estimate it (see docs/speakers.md)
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

## Notes on the Cohere engine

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
  the stretch in the Word document (see [Word document](review.md#word-document)). A wrong guess of plausible
  length is not caught.
- No language detection: `-l` must name the language (default `de`).
- Licensed CC BY-NC 4.0, like the Whisper fine-tune. 4.1 GB download.

## Notes on the Swiss German Whisper model

- It normalizes Swiss German into Standard German rather than preserving dialect
  spelling. It is licensed CC BY-NC 4.0.
- Segment and subtitle times come from cross-attention word alignment, not the
  model's own timestamp tokens, which are seconds off on this fine-tune.
- Audio is cut into hard 30 s windows with no overlap, so a word straddling a cut
  can be garbled. Over a 1 h interview that is ~120 cuts and an estimated ~2 % WER
  floor. See section A1 of [mds/OPEN_POINTS.md](../mds/OPEN_POINTS.md).
- `Flix-AI/flix-swissgerman-full` (full large-v3 fine-tune, bf16) is the model the
  fidelity measurements in [benchmarks.md](benchmarks.md#fidelity-checking) were taken with; pass it with `-m` to compare.
- The HF engine has no `--list-languages` of its own; `-l` defaults to `de`, which is
  what the Swiss German fine-tunes are trained to emit.

## whisper.cpp models

| Model | Parameters | Size | Speed | Accuracy | Recommended For |
|-------|-----------|------|-------|----------|-----------------|
| `tiny` | ~39M | ~75MB | Fastest | Basic | Quick tests |
| `base` | ~74M | ~142MB | Very fast | Good | Fast processing |
| `small` | ~244M | ~466MB | Fast | Better | Balanced use |
| `medium` | ~769M | ~1.5GB | Moderate | Great | Production |
| `large-v3` | ~1.54B | ~3GB | Good | Best | Multilingual, technical content (default) |
| `turbo` | ~809M | ~1.6GB | Fast | Excellent | Quick + accurate |

**Default:** `large-v3` (best for German with English technical terms)

## Supported File Formats

All audio/video formats supported by ffmpeg:
- **Video:** .mp4, .avi, .mov, .mkv, .webm, .flv
- **Audio:** .mp3, .wav, .m4a, .flac, .ogg, .aac

Every input is decoded through ffmpeg to 16 kHz mono, so WAV files at any sample
rate, bit depth, or channel count work.

## Examples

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

## Sentence formatting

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
