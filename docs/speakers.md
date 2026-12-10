# Speaker labels

How `--speakers` labels who speaks, why Nemotron is the default diarizer, and the
tools used to compare speaker setups against corrected transcripts. Back to the
[README](../README.md).


`--speakers N` (or `--speakers auto`) runs a local diarizer alongside any engine
and labels every word with a speaker. On Apple Silicon that is NVIDIA Nemotron 3
Diarization through MLX; on Linux and Windows, through Transformers on CUDA, XPU or
CPU (see below); anywhere else it is pyannote Community-1. `--diarizer
pyannote` or `--diarizer nemotron` picks one. Words are grouped into speaker
turns:

```
[00:01:04.640 --> 00:01:06.620] SPEAKER_01: Nein, alles klar,
```

Before the first run with pyannote (Nemotron needs no token):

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

Diarization runs on CUDA or MPS. **On an Intel iGPU, pyannote runs on the CPU** (it
has no XPU path here) **and Nemotron on XPU**, which has not been tried on an Intel
machine yet. `-e cpp --speakers` switches
whisper.cpp to word-level output.

## Nemotron, the default diarizer

On Apple Silicon, `--speakers` uses
[NVIDIA Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization),
run through MLX from
[mlx-community/Nemotron-3-Diarization](https://huggingface.co/mlx-community/Nemotron-3-Diarization)
(about 200 MB, downloaded on first use, no token needed). On Linux and Windows the
same NVIDIA checkpoint runs through Transformers
([`nvidia/Nemotron-3-Diarization`](https://huggingface.co/nvidia/Nemotron-3-Diarization),
cached after the first download) on CUDA, XPU, or CPU. Machines without MLX or
transformers 5.27 (or run with `--diarizer pyannote`) use pyannote
Community-1, which needs `HF_TOKEN`. To use pyannote anyway:

```bash
uv run transcribe.py interview.m4a -e cohere --speakers 2 --diarizer pyannote
uv run interview.py --diarizer pyannote
```

The model gives a probability for each of up to eight speaker slots every 10 ms. A
slot counts as speaking above 0.5. Where two speak at once, the more probable one
gets the stretch; the overlap is still recorded in the JSON output. With
`--speakers N`, only the N slots that speak longest are kept, so `--speakers 2`
drops a stray third voice instead of labelling it. The model card names no German
in its training data, and long recordings are processed in 30 s windows with a
speaker memory, so check an hour-long interview for speakers swapping labels.

Why it is the default (2026-11-23, three interviews, 155 min, one of them a phone
call with a quieter interviewee):

- In a blind listening test of spots where the two disagreed
  (`listening_list.py`), Nemotron's version was right at 24 spots and pyannote's
  at 10; at the 9 spots where they gave words to different speakers, Nemotron was
  right every time. That held for the phone interview too (8 to 2).
- Against the corrected transcripts it put half as many words under the wrong
  speaker (60 against 118), missed 5 speaker changes instead of 16, and found 21
  of 24 short turns instead of 14.
- It diarizes an hour in about 6 s, against about 2.5 min for pyannote.

Its word error rate against the corrected transcripts was higher (10.9 % against
7.7 %). Those transcripts were edited from pyannote output, though, and the
listening test showed they kept pyannote's errors at many of the spots where they
agree with it.

## Evaluating speaker setups

### Measuring errors at speaker changes

`speaker_switch_eval.py` compares a raw transcript with its corrected version, both
as Word documents from `transcript_to_docx.py` or as `--speakers` `.txt` files. It
prints only counts and rates, never transcript text or speaker names, so the output
can be shared when the interviews cannot.

```bash
uv run speaker_switch_eval.py interview_raw.docx interview_corrected.docx
```

It reports the word error rate overall and by distance to the nearest speaker
change, how many correctly heard words sit under the wrong speaker, how many
speaker changes are in the same place, shifted, missing or added, and what became
of turns of three words or fewer. `--near` sets how many words on either side of a
change count as near it (default 5), `--short` the short-turn length, and
`--json FILE` saves the numbers, for example to compare two diarization setups
against the same corrected transcript.

Words are compared lowercased, without punctuation and with `ß` as `ss`. Numbers
are not folded (`80` against `achtzig` is an error), and names replaced during
anonymization count as errors too, so compare versions from before that step. A
reference made by correcting the raw transcript leans towards that transcript:
errors nobody noticed are not counted.

### Comparing speaker setups on whole interviews

`compare_setups.py` transcribes each interview in a folder with several speaker
setups and scores every result against the interview's corrected Word document.
Put the audio and the corrected documents in one folder, paired by name
(`NB01.m4a` with `NB01.docx` or `NB01 korrigiert.docx`). `ba_testing/` is
git-ignored, so a folder inside it stays out of the repository:

```bash
uv run compare_setups.py ba_testing/full
```

The setups are `pyannote`, `pyannote+bridge`, `nemotron`, `nemotron+bridge`
(`--bridge-interjections`) and `none` (no diarization). `--setups nemotron
pyannote` runs only some of them. Each diarizer runs once per interview and is
shared by its two setups. Plan for several minutes per setup and audio hour on
the M4 Pro. Finished setups are skipped on a rerun, so an interrupted run
continues where it stopped. `--score-only` rescores without transcribing, for
example after fixing a corrected document, and `--force` transcribes again.

Everything goes to `FOLDER/comparison/`:

- `summary.md` and `summary.csv`: one row per interview and setup, then totals
  per setup over all interviews. They cover word error rate (overall, near speaker
  changes, away from them), words under the wrong speaker, speaker changes found,
  shifted, missing or extra, short turns found, lost and inserted stretches,
  flagged short turns, and run time. Counts only, no transcript text. `summary.md`
  ends with a key to the columns.
- `<interview>/<setup>_transcript.txt`, with `.json` and `.suspects.json`: the raw
  transcripts. Turn one into a Word document to listen to a passage:
  `uv run transcript_to_docx.py ba_testing/full/comparison/NB01/nemotron_transcript.txt`.
- `<interview>/diarization_<diarizer>.json` and `timings.json`: the cached speaker
  turns and the run times.

Each raw transcript is cut to the stretch it shares with the correction, so small
talk that was recorded but not corrected does not count (the `trimmed raw`
column). The caveats of `speaker_switch_eval.py` apply: the corrected transcripts
lean towards the raw transcript they were edited from, and spoken fillers nobody
typed count against the setups that hear them.

#### Listening to where two setups disagree

The corrected transcripts were edited from one raw transcript, so word error
rates favour the setup that produced it. To decide between two setups without
that bias, listen to the places where they disagree. `listening_list.py` lists
them blind: which setup's version is A and which is B is drawn at random for each
spot, and the corrected text is not shown.

```bash
uv run listening_list.py make ba_testing/full
```

This writes `comparison/listening_list.docx` (with its key in
`listening_list.key.json`). Per interview it lists every spot where the two
setups give words to different speakers, plus 25 spots drawn at random where they
wrote different words. Spots that differ only in fillers ("Mhm", "also", "ja") are
left out unless you pass `--fillers`. Each spot has the time to listen from (an
estimate; the spot can come up to about 15 s later) and versions A and B, with the
differing words in bold and `[speaker]` at every change. Write A, B, `beide`
(both right) or `keine` (neither) in the "Gehört" column, save, then:

```bash
uv run listening_list.py tally ba_testing/full
```

For each interview and overall, the tally counts how often only the first setup,
only the second, both or neither was right. It splits the counts into word and
speaker spots, and by which version the corrected transcript had. Counts only.
`--first` and `--second` pick the setups (default `pyannote` and `nemotron`),
`--sample` the number of word spots, and `make` refuses to overwrite a list that
may hold verdicts unless you pass `--overwrite`.
