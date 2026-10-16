"""LLM check for deid_flag.py: drop flags that are clearly not names.

The detectors are tuned for recall and also flag job titles ("Rektor"),
generic nouns ("Schule", "Kanton") and the odd filler word. A local LLM reads
each turn with its flagged spans and answers, per span, ``name``,
``not_name`` or ``unsure``. Only ``not_name`` is dropped; seeded names are
always kept. Runs against a local Ollama server only, so transcripts never
leave the machine.
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable
from urllib.parse import urlparse

DEFAULT_URL = "http://localhost:11434"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
VERDICTS = ("name", "not_name", "unsure")

SYSTEM_PROMPT = """\
Du prüfst Markierungen in einem transkribierten Forschungsinterview über berufliche \
Laufbahnen. Die Markierungen sollen Namen finden, die für die Anonymisierung ersetzt \
werden müssen. Entscheide für jede Markierung im Kontext des Textes:

"name": die Markierung bezeichnet eine bestimmte Person, einen bestimmten Ort oder eine \
bestimmte Organisation mit Eigennamen. Dazu gehören auch Vornamen allein, Nachnamen \
allein, Spitznamen, Namen mit Anrede ("Herr Wyss"), Ortsnamen, Strassen, Kantone, \
Länder, Firmen, Schulen und Hochschulen mit Namen, Abkürzungen solcher Namen ("BBZ", \
"PH Zug") und bekannte Firmen oder Marken ("Coop", "SBB").

"not_name": die Markierung ist sicher kein Name, sondern zum Beispiel eine \
Berufsbezeichnung oder Funktion ("Rektor", "Schulleiterin", "Elektroniker"), ein \
Gattungsbegriff ("Schule", "Kanton", "Firma", "Lehrerzimmer"), eine Bezeichnung für \
eine Person ohne Namen ("mein Vater", "meine Frau"), ein Datum oder eine Zeitangabe, \
eine Abschluss- oder Weiterbildungsart ("CAS", "Lehre"), ein Pronomen, ein Füllwort \
oder ein Bruchstück.

"unsure": du bist nicht sicher. Ein Wort, das sowohl Ortsname als auch gewöhnliches \
Wort sein kann ("Wald", "Au", "Horn"), ist "name", wenn es im Kontext ein Ort ist.

Im Zweifel antworte "unsure": ein übersehener Name ist schlimmer als eine überflüssige \
Markierung. Gib zu jeder Markierung eine kurze Begründung (wenige Wörter)."""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "verdict": {"type": "string", "enum": list(VERDICTS)},
                    "reason": {"type": "string"},
                },
                "required": ["id", "verdict", "reason"],
            },
        }
    },
    "required": ["items"],
}

# Takes (system prompt, user prompt) and returns the parsed JSON answer
Ask = Callable[[str, str], dict]


def check_local_url(url: str) -> str:
    host = urlparse(url).hostname
    if host not in LOCAL_HOSTS:
        raise ValueError(f"the LLM must run on this machine (localhost), not {host!r}")
    return url.rstrip("/")


def ollama_ask(
    model: str, url: str = DEFAULT_URL, think: bool = False, timeout: float = 300
) -> Ask:
    """An ``Ask`` that queries a local Ollama server with a JSON-schema constrained answer.

    ``think`` lets reasoning models reason before answering, which makes each call
    about ten times slower; the verdicts here rarely need it.
    """
    endpoint = f"{check_local_url(url)}/api/chat"

    def ask(system: str, prompt: str) -> dict:
        body = json.dumps({
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "format": RESPONSE_SCHEMA,
            "stream": False,
            "think": think,
            # Deterministic: the same flag in the same context gets the same verdict.
            # One turn plus its flags fits in 8K tokens; Ollama's default context
            # is far larger and doubles the memory the model takes (16 GB for Gemma 4 12B).
            "options": {"temperature": 0, "num_ctx": 8192},
        }).encode()
        request = urllib.request.Request(
            endpoint, body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            answer = json.loads(response.read())
        return json.loads(answer["message"]["content"])

    return ask


def build_prompt(text: str, spans: list[tuple[int, str, str]]) -> str:
    """``spans`` holds (id, flagged text, category) for one turn."""
    listed = "\n".join(f'{id_}: "{span}" (vermutet: {category})' for id_, span, category in spans)
    return f"Text:\n{text}\n\nMarkierungen:\n{listed}"


def check_flags(turns, flags, ask: Ask, progress: Callable[[str], None] = lambda _: None):
    """Set ``verdict`` and ``reason`` on every flag, one LLM call per turn."""
    by_turn: dict[int, list] = {}
    for flag in flags:
        by_turn.setdefault(flag.turn, []).append(flag)
    for done, (turn, turn_flags) in enumerate(sorted(by_turn.items()), start=1):
        progress(f"Checking turn {turn + 1} ({done}/{len(by_turn)}, {len(turn_flags)} flags)")
        spans = [(id_, flag.text, flag.category) for id_, flag in enumerate(turn_flags)]
        try:
            items = ask(SYSTEM_PROMPT, build_prompt(turns[turn].text, spans)).get("items", [])
        except (OSError, ValueError, KeyError) as error:
            progress(f"  LLM failed on turn {turn + 1}, keeping its flags: {error}")
            items = []
        answers = {item.get("id"): item for item in items if isinstance(item, dict)}
        for id_, flag in enumerate(turn_flags):
            answer = answers.get(id_, {})
            verdict = answer.get("verdict")
            flag.verdict = verdict if verdict in VERDICTS else "unsure"
            flag.reason = answer.get("reason") or None
    return flags


def keep(flag) -> bool:
    """Seeded names always stay; otherwise only a confident "not a name" drops a flag."""
    return flag.verdict != "not_name" or "seed" in flag.source.split("+")
