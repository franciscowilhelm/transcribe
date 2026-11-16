# Demo run of `interview.py`

A complete run of the wizard on a synthetic interview, to show what using it looks like.
No real interview data: the audio is macOS speech synthesis (`say`, voices Anna and Reed)
reading four turns of `tests/fixtures/deid_synthetic_interview.txt`, which is made up.

| File | What it is |
|---|---|
| `interview_demo.m4a` | The input audio, about 3 minutes, made by `make_audio.sh` |
| `screenshots/1_fragen.png` … `4_namen_und_word.png` | The terminal during `uv run interview.py`, from file choice to the finished Word document |
| `interview_demo_transcript.txt` | Transcript with speaker labels (Cohere engine) |
| `interview_demo_transcript.flags.json` | Name flags from `deid_flag.py` (no LLM check) |
| `interview_demo_transcript.docx` | Word document with the flagged names highlighted |

The transcript has errors ("Aufgewichtsen", "Luke"): the model is tuned for Swiss German
and the synthetic voice reads Standard German robotically. Real recordings do better, but
every transcript still needs checking against the audio.

The screenshots were recorded from the actual run; long absolute paths were shortened to
`demo/…` and library warnings left out.
