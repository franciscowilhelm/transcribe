# Interview Transcription

Local transcription of Swiss German interviews into Standard German text, with speaker
labels, a Word document for checking, and name flags for de-identification. Everything
runs on the machine the audio is on: no audio or transcript leaves it.

## Features

- **Transcription** of Swiss German speech into Standard German text with
  [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0),
  or with Swiss German fine-tunes of Cohere Transcribe 1 and Whisper. whisper.cpp
  covers Standard German, English and other languages.
- **Speaker labels** with
  [NVIDIA Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization)
  (no account needed) or pyannote Community-1. With Cohere, every speaker turn is
  transcribed on its own, so the text follows the speakers.
- **A Word document** for checking against the audio: speaker names in colour and a
  small start time on every turn, which Word can hide once the text is checked.
- **Name flags for de-identification:** two GLiNER models and spaCy find persons,
  places and organizations, and an optional local LLM drops flags that are not names.
  The Word document highlights what remains for a reviewer to anonymize.
- **Warnings instead of silent errors:** with Cohere, runaway decoding (repetition
  loops, implausibly dense text) is detected, listed after the run, and can be marked in the
  Word document.
- **An interactive wizard** (`interview.py`) runs all of it for one or several
  interviews and asks for the speaker names along the way.
- **Runs on** Apple Silicon (MPS, MLX), NVIDIA GPUs on Linux and Windows (CUDA), Intel
  iGPUs (XPU), or the CPU.

## Pipeline

```mermaid
flowchart TD
    A["Audio or video<br/>(m4a, mp3, wav, mp4, …)"] --> D

    subgraph T ["transcribe.py -e cohere2 --speakers"]
        D["Who speaks when<br/>Nemotron 3 Diarization (default) or pyannote"] --> S["Speech to text, turn by turn<br/>Cohere Transcribe 2.0"]
    end

    S --> TXT["Transcript .txt<br/>timestamped speaker turns<br/>(also srt, vtt, json)"]
    TXT --> COR(["Correct the .txt against the audio"])
    COR --> F

    subgraph N ["deid_flag.py"]
        F["Find names<br/>GLiNER × 2 + spaCy"] --> LLM["Optional: a local LLM<br/>drops flags that are not names"]
    end

    LLM --> J["Flags .flags.json"]
    J --> DOC["Word document with names highlighted<br/>(transcript_to_docx.py --flags)"]
    DOC --> R(["A reviewer anonymizes"])
```

The chart shows the interview setup, which the wizard picks wherever Cohere 2.0 can
run, and the Cohere 1 fine-tune elsewhere. `transcribe.py` without `-e` uses the
Swiss German Whisper fine-tune instead; Whisper transcribes the whole recording and
its words are then matched to the speakers.

`interview.py` walks through the chart. It transcribes, shows each speaker's first lines so
you can name them, and then asks whether to flag names now. Flags point at character
positions in the `.txt`, so the usual route is to stop there, correct the transcript,
and run the wizard again on the corrected `_transcript.txt` files. Several interviews
can go through together, so a name found in one is flagged in all. A Word document
without flags, for listening and correcting in Word, is one `transcript_to_docx.py`
call away.

![The wizard showing each speaker's first lines and asking for their names](demo/screenshots/3_sprecher.png)

A complete run on a synthetic interview, with all its outputs, is in
[demo/](demo/README.md).

## Quick start

Install [uv](https://docs.astral.sh/uv/) and ffmpeg (`brew install ffmpeg` on macOS,
`winget install Gyan.FFmpeg` on Windows), then in this folder:

```bash
uv sync
```

On Windows, add the GPU build of torch: `uv sync --extra cuda` for NVIDIA or
`uv sync --extra xpu` for Intel. Then start the wizard:

```bash
uv run interview.py
```

`--dry-run` asks everything and prints the commands without running them. Or run the steps by hand, here for an interview with two speakers:

```bash
uv run transcribe.py interview.m4a -e cohere2 --speakers 2
```

```bash
uv run deid_flag.py interview_transcript.txt
```

```bash
uv run transcript_to_docx.py interview_transcript.txt --flags interview_transcript.flags.json --speaker-name SPEAKER_00=Interviewerin --speaker-name SPEAKER_01=Befragte
```

The first run downloads the models (about 4 GB for Cohere 2.0 and 1.1 GB for each
GLiNER model). [docs/cheatsheet.html](docs/cheatsheet.html) is a one-page reference
for the interview workflow.

## Platforms

| Platform | Transcription | Speaker labels | Install |
|---|---|---|---|
| Mac, Apple Silicon | Cohere 2.0 (MPS) | Nemotron (MLX) | `uv sync` |
| Linux, NVIDIA | Cohere 2.0 (CUDA) | Nemotron (CUDA) | `uv sync` |
| Windows, NVIDIA | Cohere 2.0 (CUDA) | Nemotron (CUDA) | `uv sync --extra cuda` |
| Windows, Intel iGPU | Cohere 1 fine-tune | Nemotron (XPU, untested) | `uv sync --extra xpu` |

Python 3.13, uv and ffmpeg are needed everywhere; NVIDIA cards need to be RTX 20xx or
newer, with driver 580 or later. As a guide, 16 GB of memory (or a GPU with 8 GB of
VRAM) runs the whole pipeline, 24 GB leaves room for the LLM check, and the models
need about 20 GB of disk. Details, GPU notes and troubleshooting are in
[docs/setup.md](docs/setup.md).

## Scripts

| Script | What it does |
|---|---|
| `interview.py` | The wizard: transcription, name flags and Word documents in one go |
| `transcribe.py` | Transcription, optionally with speaker labels (`--speakers`); `-e` picks the engine, Whisper by default |
| `deid_flag.py` | Flags persons, places and organizations for de-identification |
| `transcript_to_docx.py` | Speaker-labelled transcript to a Word document |
| `extract_speaker.py` | One speaker's turns from Word documents, as a table |
| `format_transcript.py` | One sentence per line, for transcripts without speaker labels |
| `translate.py` | Translation of text and subtitle files with NLLB |
| `extract_pptx.py` | Text out of PowerPoint decks |
| `compare_setups.py`, `listening_list.py`, `speaker_switch_eval.py` | Comparing speaker setups against corrected transcripts |
| `benchmark_swissdial.py`, `fidelity_check.py`, `compare_transcripts.py` | Model benchmarks and spot checks |

## Documentation

- [docs/setup.md](docs/setup.md): installation, platforms, NVIDIA and Intel GPU
  notes, troubleshooting
- [docs/transcription.md](docs/transcription.md): the engines and their options and
  caveats, sentence formatting, translation
- [docs/speakers.md](docs/speakers.md): speaker labels, why Nemotron is the default,
  comparing speaker setups
- [docs/review.md](docs/review.md): the Word document, name flags and the LLM check
- [docs/benchmarks.md](docs/benchmarks.md): speed and accuracy measurements
- [mds/OPEN_POINTS.md](mds/OPEN_POINTS.md): open questions, decisions and the
  evidence behind them

Tests run with `uv run pytest`.

## License

The code is released under the [MIT License](LICENSE). The models it downloads have
their own licenses: Cohere Transcribe 2.0 is Apache 2.0; the Swiss German Cohere and
Whisper fine-tunes and the NLLB translation model are CC BY-NC 4.0 (non-commercial use
only); pyannote, Nemotron, GLiNER and the LLM weights come with the terms on their
model cards.
