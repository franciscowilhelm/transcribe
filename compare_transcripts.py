"""Spot-check two raw transcripts against a corrected one, passage by passage.

Typical use: the corrected transcript was made by fixing the baseline model's
output (Cohere 1), and a candidate model (Cohere 2) transcribed the same audio.
Word error rates are biased towards the baseline there, since an error nobody
caught counts as correct. This lists every passage where the three differ, so
each can be checked against the audio, grouped by what the difference suggests:

- the candidate differs and the correction kept the baseline: an error of the
  candidate, or an error of the baseline that was not caught;
- the correction changed the baseline and the candidate already had it;
- the correction changed the baseline and the candidate agrees with the
  baseline: both models heard the same, so check the correction;
- all three differ.

Inputs are Word documents from transcript_to_docx.py (corrections included,
tracked changes read as accepted) or transcribe.py --speakers .txt files.
Words are compared lowercased, without punctuation, with ß as ss and without
fillers ("äh"). The report is a local HTML file; the terminal shows counts only.

    uv run compare_transcripts.py corrected.docx cohere1.docx cohere2.docx
"""

from __future__ import annotations

import argparse
import difflib
import html
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from console import force_utf8

FILLERS = {"äh", "ähm", "äm", "ehm", "eh", "öh", "öhm", "hm", "hmm", "mhm", "mm"}
CLOCK = re.compile(r"^\s*((?:\d{1,2}:)?\d{1,2}:\d{2})[\s ]+")
SPEAKER_STYLE = "Transcript Speaker"
SKIP_PREFIXES = ("Markiert zur Anonymisierung", "Automatisch markiert")

CATEGORIES = {
    "candidate": "{c} differs, the correction kept {b}",
    "candidate_right": "Correction changed {b}, {c} already had it",
    "models_agree": "Correction changed {b}, {c} agrees with {b}",
    "all_differ": "All three differ",
}
CATEGORY_HINTS = {
    "candidate": "An error of {c}, or one of {b} that the correction missed.",
    "candidate_right": "{c} got right what had to be corrected in {b}.",
    "models_agree": "Both models heard the same; check the correction.",
    "all_differ": "",
}


@dataclass
class Word:
    text: str  # as written
    key: str  # as compared
    time: float | None  # estimated seconds into the recording


@dataclass
class Passage:
    category: str
    time: float | None
    ref: tuple[int, int]  # word range in the corrected transcript
    base: tuple[int, int]
    cand: tuple[int, int]


def normalize(token: str) -> str:
    token = token.lower().replace("ß", "ss")
    return re.sub(r"[^\w]", "", token)


def compared_tokens(text: str) -> list[tuple[int, str, str]]:
    """(position, token, key) of each word of ``text`` that takes part in the comparison."""
    result = []
    for position, token in enumerate(text.split()):
        key = normalize(token)
        if key and key not in FILLERS:
            result.append((position, token, key))
    return result


def parse_clock(text: str) -> float:
    parts = [int(p) for p in text.split(":")]
    seconds = 0
    for part in parts:
        seconds = seconds * 60 + part
    return float(seconds)


def docx_turns(path: Path) -> list[tuple[float | None, str]]:
    """(start, text) per transcript paragraph of a Word document."""
    import docx
    from docx.oxml.ns import qn

    turns = []
    for paragraph in docx.Document(str(path)).paragraphs:
        if paragraph.style is not None and paragraph.style.name == SPEAKER_STYLE:
            continue
        if paragraph.style is not None and paragraph.style.name.startswith("Heading"):
            continue
        # Every w:t, inserted text included; deleted text is w:delText
        text = "".join(t.text or "" for t in paragraph._p.iter(qn("w:t"))).strip()
        if not text or text.startswith(SKIP_PREFIXES):
            continue
        match = CLOCK.match(text)
        if match:
            turns.append((parse_clock(match[1]), text[match.end():]))
        elif turns:
            # A paragraph without a time continues the turn before it
            start, previous = turns[-1]
            turns[-1] = (start, f"{previous} {text}")
        else:
            turns.append((None, text))
    return turns


def txt_turns(path: Path) -> list[tuple[float | None, str]]:
    from transcript_to_docx import parse_transcript

    return [(t.start, t.text) for t in parse_transcript(path.read_text(encoding="utf-8"))]


def load_words(path: Path) -> list[Word]:
    """Compared words of a transcript, each with a time estimated within its turn."""
    turns = docx_turns(path) if path.suffix.lower() == ".docx" else txt_turns(path)
    words: list[Word] = []
    for index, (start, text) in enumerate(turns):
        count = len(text.split())
        end = next((s for s, _ in turns[index + 1:] if s is not None), None)
        for position, token, key in compared_tokens(text):
            time = start
            if start is not None and end is not None and end > start:
                time = start + (end - start) * position / max(count, 1)
            words.append(Word(token, key, time))
    return words


def span_map(ref: list[str], hyp: list[str]) -> tuple[list[bool], list[int], list[int]]:
    """Per reference word: differs?, and where it starts and ends in ``hyp``.

    Inserted words are counted as a difference of the reference word they
    precede (or of the last word, at the end).
    """
    n = len(ref)
    differs = [False] * n
    starts = [0] * (n + 1)
    ends = [0] * (n + 1)
    opcodes = difflib.SequenceMatcher(None, ref, hyp, autojunk=False).get_opcodes()
    inserted_before: dict[int, int] = {}
    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            for k in range(i2 - i1):
                starts[i1 + k] = j1 + k
                ends[i1 + k] = j1 + k + 1
        elif tag == "insert":
            if i1 < n:
                differs[i1] = True
                inserted_before[i1] = j1
            elif n:
                differs[n - 1] = True
                ends[n - 1] = j2
        else:  # replace, delete
            for k in range(i1, i2):
                differs[k] = True
                starts[k] = j1
                ends[k] = j2
    # A word after an insertion starts where the inserted words start
    for i, j in inserted_before.items():
        starts[i] = j
    return differs, starts, ends


def passages(
    ref: list[Word], base: list[Word], cand: list[Word], merge: int = 0
) -> list[Passage]:
    """Runs of differing reference words, merged when ``merge`` words or fewer apart."""
    keys = [w.key for w in ref]
    base_differs, base_start, base_end = span_map(keys, [w.key for w in base])
    cand_differs, cand_start, cand_end = span_map(keys, [w.key for w in cand])
    differing = [i for i in range(len(ref)) if base_differs[i] or cand_differs[i]]
    runs: list[list[int]] = []
    for i in differing:
        if runs and i - runs[-1][1] <= merge + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    result = []
    for first, last in runs:
        b = (base_start[first], max(base_start[first], base_end[last]))
        c = (cand_start[first], max(cand_start[first], cand_end[last]))
        ref_keys = keys[first:last + 1]
        base_keys = [w.key for w in base[b[0]:b[1]]]
        cand_keys = [w.key for w in cand[c[0]:c[1]]]
        if base_keys == ref_keys:
            category = "candidate"
        elif cand_keys == ref_keys:
            category = "candidate_right"
        elif cand_keys == base_keys:
            category = "models_agree"
        else:
            category = "all_differ"
        time = next((w.time for w in ref[first:last + 1] if w.time is not None), None)
        if time is None:
            time = next((w.time for w in base[b[0]:b[1]] if w.time is not None), None)
        result.append(Passage(category, time, (first, last + 1), b, c))
    return result


def clock(seconds: float | None) -> str:
    if seconds is None:
        return "–"
    seconds = int(seconds)
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def snippet(words: list[Word], span: tuple[int, int], context: int) -> str:
    before = " ".join(w.text for w in words[max(0, span[0] - context):span[0]])
    inside = " ".join(w.text for w in words[span[0]:span[1]]) or "∅"
    after = " ".join(w.text for w in words[span[1]:span[1] + context])
    return (
        f'<span class="ctx">{html.escape(before)}</span> '
        f"<mark>{html.escape(inside)}</mark> "
        f'<span class="ctx">{html.escape(after)}</span>'
    )


def render(
    found: list[Passage], ref: list[Word], base: list[Word], cand: list[Word],
    names: tuple[str, str, str], title: str, context: int,
) -> str:
    ref_name, base_name, cand_name = names
    label = lambda text: text.format(b=base_name, c=cand_name)  # noqa: E731
    counts = {key: sum(p.category == key for p in found) for key in CATEGORIES}
    buttons = "".join(
        f'<label><input type="checkbox" data-cat="{key}" checked> '
        f'<span class="tag {key}">{html.escape(label(text))}</span> ({counts[key]})</label>'
        for key, text in CATEGORIES.items()
    )
    rows = []
    for number, p in enumerate(found, start=1):
        hint = label(CATEGORY_HINTS[p.category])
        rows.append(
            f'<section class="p" data-cat="{p.category}">'
            f'<div class="head"><b>#{number}</b> <span class="time">≈ {clock(p.time)}</span> '
            f'<span class="tag {p.category}">{html.escape(label(CATEGORIES[p.category]))}</span> '
            f'<span class="hint">{html.escape(hint)}</span>'
            f'<label class="done"><input type="checkbox"> checked</label></div>'
            f'<table><tr><th>{html.escape(ref_name)}</th><td>{snippet(ref, p.ref, context)}</td></tr>'
            f'<tr><th>{html.escape(base_name)}</th><td>{snippet(base, p.base, context)}</td></tr>'
            f'<tr><th>{html.escape(cand_name)}</th><td>{snippet(cand, p.cand, context)}</td></tr>'
            "</table></section>"
        )
    return f"""<!DOCTYPE html>
<html lang="de"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
body {{ font: 15px/1.5 -apple-system, system-ui, sans-serif; max-width: 70rem; margin: 2rem auto; padding: 0 1rem; color: #222; }}
h1 {{ font-size: 1.3rem; }}
.filters {{ position: sticky; top: 0; background: #fff; padding: .6rem 0; border-bottom: 1px solid #ddd; display: flex; flex-wrap: wrap; gap: .4rem 1.2rem; z-index: 1; }}
.p {{ border: 1px solid #ddd; border-radius: 6px; padding: .5rem .8rem; margin: .8rem 0; }}
.p.is-done {{ opacity: .45; }}
.head {{ display: flex; flex-wrap: wrap; gap: .6rem; align-items: baseline; }}
.time {{ font-variant-numeric: tabular-nums; font-weight: 600; }}
.hint {{ color: #666; font-size: .9em; }}
.done {{ margin-left: auto; font-size: .9em; }}
table {{ border-collapse: collapse; margin-top: .3rem; width: 100%; }}
th {{ text-align: left; white-space: nowrap; vertical-align: top; padding: .15rem .8rem .15rem 0; font-weight: 500; color: #555; width: 9rem; }}
td {{ padding: .15rem 0; }}
.ctx {{ color: #888; }}
mark {{ background: #fff1a8; padding: 0 .15rem; border-radius: 3px; }}
.tag {{ font-size: .85em; padding: .05rem .45rem; border-radius: 4px; }}
.candidate {{ background: #e3ecff; }} .candidate_right {{ background: #dff3e2; }}
.models_agree {{ background: #fbe3d6; }} .all_differ {{ background: #eee; }}
</style></head><body>
<h1>{html.escape(title)}</h1>
<p>{len(found)} passages where the transcripts differ ({len(ref)} words in {html.escape(ref_name)}).
Times are estimated from the position in the turn. Compared without case, punctuation and fillers.
The "checked" boxes are not saved.</p>
<div class="filters">{buttons}</div>
{''.join(rows)}
<script>
for (const box of document.querySelectorAll('.filters input')) box.addEventListener('change', () => {{
  for (const p of document.querySelectorAll('.p[data-cat="' + box.dataset.cat + '"]')) p.hidden = !box.checked;
}});
for (const box of document.querySelectorAll('.done input')) box.addEventListener('change', () => {{
  box.closest('.p').classList.toggle('is-done', box.checked);
}});
</script></body></html>"""


def main() -> int:
    force_utf8()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("corrected", type=Path, help="Corrected transcript (.docx or .txt)")
    parser.add_argument("baseline", type=Path, help="Raw output the correction started from")
    parser.add_argument("candidate", type=Path, help="Raw output of the model to compare")
    parser.add_argument("--names", default="Corrected,Cohere 1,Cohere 2",
                        help="Labels for the three, comma-separated (default: %(default)s)")
    parser.add_argument("--context", type=int, default=6, help="Words of context on each side")
    parser.add_argument("--merge", type=int, default=0,
                        help="Join differences at most this many words apart; 0 joins only "
                             "adjacent ones (default: %(default)s)")
    parser.add_argument("-o", "--output", type=Path,
                        help="Report path (default: <corrected>.compare.html)")
    args = parser.parse_args()
    names = tuple(n.strip() for n in args.names.split(","))
    if len(names) != 3:
        parser.error("--names needs three labels")
    for path in (args.corrected, args.baseline, args.candidate):
        if not path.is_file():
            parser.error(f"file not found: {path}")

    ref, base, cand = (load_words(p) for p in (args.corrected, args.baseline, args.candidate))
    found = passages(ref, base, cand, args.merge)
    output = args.output or args.corrected.with_suffix(".compare.html")
    output.write_text(
        render(found, ref, base, cand, names, args.corrected.stem, args.context), encoding="utf-8"
    )
    print(f"{len(ref)} / {len(base)} / {len(cand)} words; {len(found)} passages differ:")
    for key, text in CATEGORIES.items():
        count = sum(p.category == key for p in found)
        print(f"  {count:4d}  {text.format(b=names[1], c=names[2])}")
    print(f"✓ Report: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
