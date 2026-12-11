# Note: converting interviews in `input/`

Example files: `input/interview_A.m4a`, `input/interview_B.m4a` (Swiss German, two
speakers each, ~20–25 MB). `input/` is gitignored; keep real file names, which may
carry participant initials, out of tracked files.

## 0. One-time setup

```bash
uv sync                 # macOS or Linux + NVIDIA
uv sync --extra cuda    # Windows + NVIDIA
uv sync --extra xpu     # Windows + Intel Arc/Xe
```

On Linux the PyPI torch wheel already carries CUDA; no extra is needed. Nemotron
Diarization then runs through Transformers on the GPU and needs no Hugging Face
token.

On Windows a plain `uv sync` or `uv run` installs CPU-only torch (`torch 2.15.0+cpu`)
and drops torchaudio, and Cohere 2.0, Cohere 1 and diarization then run on CPU.
After `uv sync --extra cuda`, set `UV_NO_SYNC=1` once (`setx UV_NO_SYNC 1`, new
terminal) so the plain `uv run` commands below keep the CUDA build, or write them
as `uv run --extra cuda ...`. The LLM check is unaffected either way: it runs in
the Strata or Ollama server, not in this project's torch.

On Windows and Linux the default diarizer is Nemotron 3 Diarization (through
Transformers, no token). pyannote Community-1 is the fallback and needs:

1. Accept the access conditions at
   [pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1).
2. Create a read token at <https://huggingface.co/settings/tokens>.
3. Export it (`HF_TOKEN`, kept in the untracked `.env`). Never commit it.

On macOS the default is also Nemotron 3 Diarization, through MLX; it needs no
token either.

Cohere Transcribe downloads ~4.1 GB on first use (CC BY-NC 4.0). The LLM check
needs the Strata server running with `swift-iq2_xs` in `~/.pi/agent/models.json`
(the pi setup here already has it); nothing is downloaded for it.

## 1. Transcribe with Cohere + 2-speaker diarization

```bash
uv run transcribe.py input/interview_A.m4a -e cohere2 --speakers 2
uv run transcribe.py input/interview_B.m4a -e cohere2 --speakers 2
```

Writes `input/interview_A_transcript.txt` and `input/interview_B_transcript.txt` next
to the audio. Speakers come straight from Nemotron, one timestamped line per turn:

```
[00:01:04.640 --> 00:01:06.620] SPEAKER_00: Nein, alles klar,
```

Labels are numbered by first appearance, so read the `.txt` before naming anyone:
`interview_A_transcript.txt` → likely `SPEAKER_00` = interviewer, `SPEAKER_01` =
interviewee. Short backchannels ("Mhm.", "Ja.") appear as their own turns.
`-e cohere` and `-e cohere2` have no language detection: `-l de` is the default, pass it
explicitly for other languages. `-e cohere` still works on any platform; `-e cohere2`
needs transformers with `cohere_asr_v2` and torchaudio, which macOS and Linux get from
`uv sync` and Windows from `uv sync --extra cuda`.

Correct the text either in Word after step 3, together with the de-identification, or
here in the `.txt`. Edits to the `.txt` must be finished before step 2, because the
flags point at character positions in it.

## 2. Flag names for de-identification

Give both transcripts together so a name caught in one is flagged in both:

```bash
uv run deid_flag.py input/interview_A_transcript.txt input/interview_B_transcript.txt \
    --llm swift-iq2_xs --seeds known_names.txt
```

`--seeds` is optional (participants, schools, towns; one per line, optionally
`LOCATION<TAB>name`). `--threshold` (default 0.5) trades missed names against false
flags. Produces one `.flags.json` per transcript.

`--llm` picks the server by model name. `swift-iq2_xs` is the Strata local server
pi links in `~/.pi/agent/models.json` — endpoint, API key and output cap are read
from that file, so there is no model pull and no extra RAM in the script (the
weights stay resident in the server, ~3.5 GB; 26 turns checked in ~2 min on CPU).
If Strata was closed to free VRAM for Cohere, start it again; the script says
it is not available, runs detection, then waits for it (retry every 10 s, Enter
retries, `s` skips).
Any other model name goes to a local Ollama server: `--llm gemma4:12b` needs
`ollama pull gemma4:12b` (~7.7 GB; ~3 min per 20-min interview on the M4 Pro, where
Ollama uses Metal). Ollama picks its GPU itself; the torch extras do not affect it. Omit `--llm` for 100 % recall with ~60 % of flags being real names.

The LLM drops generic nouns, titles, dates and the odd filler word; transcripts
never leave the machine. Dates, occupations and times are deliberately not
flagged. The flags are the reviewer's to-dos. Runs are not bit-identical — one
fixture run flagged two dates the next dropped.

## 3. Word documents

```bash
uv run transcript_to_docx.py input/interview_A_transcript.txt \
    --flags input/interview_A_transcript.flags.json \
    --speaker-name SPEAKER_00=Interviewerin --speaker-name SPEAKER_01=Befragte

uv run transcript_to_docx.py input/interview_B_transcript.txt \
    --flags input/interview_B_transcript.flags.json \
    --speaker-name SPEAKER_00=Interviewerin --speaker-name SPEAKER_01=Befragte
```

Gives `input/interview_A_transcript.docx` and `input/interview_B_transcript.docx`
with speakers in colour, start times in small grey type, persons highlighted in yellow,
places in green, organizations in turquoise. A `.flags.json` from an older version of
the `.txt` is refused.

After correcting in Word, hide the `Transcript Timestamp` character style
(Home → Styles → modify → Hidden) to strip all times and keep the edits.

To hand one speaker's turns to a coder:

```bash
uv run extract_speaker.py input/interview_A_transcript.docx -s Interviewerin -o a_interviewerin.tsv
```
