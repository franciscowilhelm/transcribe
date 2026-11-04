"""LLM check for deid_flag.py: drop flags that are clearly not names.

The detectors are tuned for recall and also flag job titles ("Rektor"),
generic nouns ("Schule", "Kanton") and the odd filler word. A local LLM reads
each turn with its flagged spans and answers, per span, ``name``,
``not_name`` or ``unsure``. Only ``not_name`` is dropped; seeded names are
always kept. Runs against a server on this machine only, so transcripts never
leave it.

Two servers are supported and picked by the model name in ``--llm``:

- A model listed in pi's ``models.json`` (default ``swift-iq2_xs`` on the
  Strata local llama.cpp server) is asked over the OpenAI-compatible
  ``/chat/completions`` endpoint, using the endpoint, key and output cap
  already configured for pi.
- Any other name goes to a local Ollama server, as before.
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_URL = "http://localhost:11434"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
VERDICTS = ("name", "not_name", "unsure")

# pi's model registry; the Strata server it points at is the default LLM check
PI_MODELS_PATH = Path.home() / ".pi" / "agent" / "models.json"
STRATA_MODEL = "swift-iq2_xs"
OPENAI_API = "openai-completions"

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


def read_pi_models(path: Path | None = None) -> dict:
    """pi's ``~/.pi/agent/models.json`` as a dict.

    Raises OSError when it is missing, which the caller reports as "run pi
    once, or pass --llm-url for an Ollama server".
    """
    return json.loads((path or PI_MODELS_PATH).read_text(encoding="utf-8"))


def resolve_model(model: str, path: Path | None = None) -> dict | None:
    """The Strata endpoint for ``model`` as pi configures it, or None if it is
    not in ``models.json``.

    Returns base_url, api_key and max_tokens. The endpoint must be on this
    machine, and the provider must speak the OpenAI chat API.
    """
    # Looked up per call, not as a default argument, so it can be redirected.
    path = path or PI_MODELS_PATH
    if not path.exists():
        return None
    providers = read_pi_models(path).get("providers", {})
    for name, provider in providers.items():
        if provider.get("api") != OPENAI_API:
            continue
        for entry in provider.get("models", []):
            if entry.get("id") != model:
                continue
            base_url = check_local_url(provider["baseUrl"])
            max_tokens = entry.get("maxTokens") or 1024
            api_key = provider.get("apiKey", "")
            return {
                "provider": name,
                "model": model,
                "endpoint": f"{base_url}/chat/completions",
                "api_key": api_key,
                "max_tokens": max_tokens,
            }
    return None


def strata_request_body(
    model: str, system: str, prompt: str, think: bool, max_tokens: int
) -> dict:
    """The OpenAI chat request for one turn. Pure, so the body can be tested.

    ``reasoning_effort: "none"`` is what makes the check fast: the Strata model
    is a reasoning model and thinks by default, which costs 5-10x the tokens
    per turn. ``--llm-think`` leaves reasoning on. Output is constrained to
    RESPONSE_SCHEMA, the same answer shape as the Ollama path.
    """
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "verdicts", "schema": RESPONSE_SCHEMA},
        },
        # Deterministic: the same flag in the same context gets the same verdict.
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if not think:
        body["reasoning_effort"] = "none"
    return body


def strata_ask(
    model: str = STRATA_MODEL,
    think: bool = False,
    path: Path | None = None,
    timeout: float = 300,
) -> Ask:
    """An ``Ask`` that queries the Strata server pi links in ``models.json``.

    No model pull: the server already has the weights loaded, and pi's own API
    key is reused, so there is nothing to install for this script.
    """
    target = resolve_model(model, path)
    if target is None:
        raise ValueError(
            f"{model!r} is not in {path or PI_MODELS_PATH}. Run pi once to create it, "
            f"or use --llm-url for a local Ollama server."
        )
    request_headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {target['api_key']}",
    }

    def ask(system: str, prompt: str) -> dict:
        body = json.dumps(
            strata_request_body(model, system, prompt, think, target["max_tokens"])
        ).encode()
        request = urllib.request.Request(target["endpoint"], body, headers=request_headers)
        with urllib.request.urlopen(request, timeout=timeout) as response:
            answer = json.loads(response.read())
        choices = answer.get("choices") or [{}]
        content = (choices[0].get("message") or {}).get("content")
        if not content:
            # A reasoning model that spends max_tokens thinking returns no content.
            raise ValueError("the server returned an empty answer")
        return json.loads(content)

    return ask


def make_ask(model: str, url: str, think: bool) -> Ask:
    """Pick the server for ``model``: models.json endpoint if listed, else Ollama."""
    if resolve_model(model) is not None:
        return strata_ask(model, think)
    return ollama_ask(model, url, think)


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
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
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
