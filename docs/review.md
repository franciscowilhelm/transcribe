# Word documents and name flags

Turning a speaker-labelled transcript into a Word document for checking, flagging
names for de-identification, and pulling one speaker's turns out of corrected
documents. Back to the [README](../README.md).

## From transcript to Word document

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

To correct and de-identify in one pass, flag the names first and build the document with
them highlighted (see "Flagging names for de-identification"):

```bash
# Step 2 instead: flag names, then the Word document with highlights
uv run deid_flag.py interview_transcript.txt --llm swift-iq2_xs
uv run transcript_to_docx.py interview_transcript.txt --flags interview_transcript.flags.json --speaker-name SPEAKER_00=Interviewerin --speaker-name SPEAKER_01=Befragte
```

### Where to correct the text

- **In Word, together with the de-identification** (the default in `interview.py`).
  Flag the raw transcript, then correct the text and replace the highlighted names in
  the `.docx` while listening. The flags come from the uncorrected text, so a name the
  transcription garbled may not be highlighted: watch for names while listening too.
  Do not rebuild the document from the `.txt` afterwards, because that discards the
  edits made in Word.
- **In the `.txt`, before flagging.** The flags are then computed on the corrected
  text, and a later rebuild of the Word document keeps the corrections. Finish the text
  first: flags point at character positions, so `transcript_to_docx.py` refuses a
  `.flags.json` from an older version of the `.txt`. In the wizard, answer no to "Flag
  names now?" and run it again on the corrected `_transcript.txt`.

## Word document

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

## Extracting one speaker's turns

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

## Flagging names for de-identification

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
yet (see [mds/OPEN_POINTS.md](../mds/OPEN_POINTS.md), E2). Gemma stays listed in `models.json` and still
works with `--llm unsloth/gemma-4-12B-it-qat-GGUF`. The `apiKey` is read as pi
reads it: `!command` runs the command and uses its output, the name of a set
environment variable uses that variable, anything else is the key itself.
`interview.py` offers the first of these two models that `models.json` lists.
A machine without such a server uses the Ollama path; install Ollama (see
[Prerequisites](setup.md#prerequisites)) and pull the model once:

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
