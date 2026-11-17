"""LLM check for deid_flag.py: drop flags that are clearly not names.

The detectors are tuned for recall and also flag job titles ("Rektor"),
generic nouns ("Schule", "Kanton") and the odd filler word. A local LLM reads
each turn with its flagged spans and answers, per span, ``name``,
``not_name`` or ``unsure``. Only ``not_name`` is dropped; seeded names are
always kept. Runs against a server on this machine only, so transcripts never
leave it.

Two servers are supported and picked by the model name in ``--llm``:

- A model listed in pi's ``models.json`` (``swift-iq2_xs`` on the Strata
  llama.cpp server, or ``unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF:UD-Q4_K_XL``
  in Unsloth Studio)
  is asked over the OpenAI-compatible ``/chat/completions`` endpoint, using
  the endpoint, key and output cap already configured for pi.
- Any other name goes to a local Ollama server, as before.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_URL = "http://localhost:11434"
# Context window assumed per call: Ollama's num_ctx, and the budget batches are
# packed into. One turn plus its flags fits in 8K tokens.
DEFAULT_CONTEXT = 8192
# Rough sizes for packing batches: German transcript text runs at about 3-4
# characters per token, and each verdict with its short reason about 40 tokens.
CHARS_PER_TOKEN = 3
ANSWER_TOKENS_PER_FLAG = 40
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
VERDICTS = ("name", "not_name", "unsure")

# pi's model registry; the Strata server it points at is the default LLM check
PI_MODELS_PATH = Path.home() / ".pi" / "agent" / "models.json"
STRATA_MODEL = "swift-iq2_xs"
OPENAI_API = "openai-completions"
# Sampling a model's vendor recommends (NVIDIA: temperature 1.0 and top_p 0.95 for
# Nemotron E4B, with reasoning on or off). Other models are asked at temperature 0.
MODEL_SAMPLING = {
    "unsloth/NVIDIA-Nemotron-3.5-Bolt-E4B-GGUF:UD-Q4_K_XL": {"temperature": 1.0, "top_p": 0.95},
}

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


def resolve_api_key(value: str) -> str:
    """The key pi would use for a models.json ``apiKey`` value.

    As in pi: ``!command`` runs the command and uses its output, the name of a
    set environment variable uses that variable, anything else is the key itself.
    """
    if value.startswith("!"):
        result = subprocess.run(
            value[1:], shell=True, capture_output=True, text=True, timeout=30
        )
        if result.returncode:
            raise ValueError(f"the apiKey command in models.json failed (exit {result.returncode})")
        return result.stdout.strip()
    if re.fullmatch(r"[A-Z_][A-Z0-9_]*", value) and value in os.environ:
        return os.environ[value]
    return value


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
            api_key = resolve_api_key(provider.get("apiKey", ""))
            return {
                "provider": name,
                "model": model,
                "base_url": base_url,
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
    body.update(MODEL_SAMPLING.get(model, {}))
    if not think:
        body["reasoning_effort"] = "none"
    return body


def strata_ask(
    model: str = STRATA_MODEL,
    think: bool = False,
    path: Path | None = None,
    timeout: float = 1800,  # batched calls on a slow-prefill server take minutes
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


# How often an unavailable server is asked again, and how long a run without a
# terminal waits for it before going on without the LLM check.
RETRY_SECONDS = 10
UNATTENDED_WAIT_SECONDS = 30 * 60


class LocalLLM:
    """An ``Ask`` plus a way to tell whether its server is up.

    The server is often not running yet: on a GPU box Strata is closed during
    transcription to free VRAM for Cohere. ``probe`` returns None when the
    server answers, otherwise a short reason, so the check can wait for it.
    """

    def __init__(
        self, ask: Ask, probe: Callable[[], str | None], label: str,
        max_output: int | None = None,
    ):
        self._ask = ask
        self.probe = probe
        self.label = label
        self.max_output = max_output  # the server's output cap per call, if any
        self.skipped = False  # set when the user or a timeout gives up on it

    def __call__(self, system: str, prompt: str) -> dict:
        return self._ask(system, prompt)


def http_probe(url: str, headers: dict[str, str] | None = None) -> str | None:
    """None if ``url`` answers 200; else why not. 503 means "still loading"."""
    request = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=5):
            return None
    except urllib.error.HTTPError as error:
        if error.code == 503:
            return "still loading the model"
        return None  # the server answers; the call itself will report real errors
    except (urllib.error.URLError, OSError) as error:
        reason = getattr(error, "reason", error)
        return f"not reachable ({reason})"


def ollama_probe(url: str, model: str) -> Callable[[], str | None]:
    tags_url = f"{check_local_url(url)}/api/tags"
    wanted = model if ":" in model else f"{model}:latest"

    def probe() -> str | None:
        try:
            with urllib.request.urlopen(tags_url, timeout=5) as response:
                names = {m.get("name") for m in json.loads(response.read()).get("models", [])}
        except (urllib.error.URLError, OSError, ValueError) as error:
            return f"not reachable ({getattr(error, 'reason', error)})"
        if wanted not in names:
            return f"running, but {model} is not pulled (ollama pull {model})"
        return None

    return probe


def make_ask(model: str, url: str, think: bool, context: int = DEFAULT_CONTEXT) -> LocalLLM:
    """Pick the server for ``model``: models.json endpoint if listed, else Ollama.

    ``context`` is the window Ollama is asked to allocate; Strata's is set on
    the server itself.
    """
    target = resolve_model(model)
    if target is not None:
        headers = {"Authorization": f"Bearer {target['api_key']}"}
        return LocalLLM(
            strata_ask(model, think),
            lambda: http_probe(f"{target['base_url']}/models", headers),
            f"{model} at {target['base_url']}",
            max_output=target["max_tokens"],
        )
    return LocalLLM(
        ollama_ask(model, url, think, num_ctx=context),
        ollama_probe(url, model), f"Ollama {model} at {url}",
    )


def read_key(timeout: float) -> str | None:
    """Wait up to ``timeout`` s for a key: "" for Enter, a lowercase letter, or None.

    Without a terminal (e.g. output piped to a log) it only waits.
    """
    if not (sys.stdin and sys.stdin.isatty()):
        time.sleep(timeout)
        return None
    if os.name == "nt":
        import msvcrt

        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if msvcrt.kbhit():
                key = msvcrt.getwch()
                return "" if key in "\r\n" else key.lower()
            time.sleep(0.05)
        return None
    import select

    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    return sys.stdin.readline().strip().lower()[:1] if ready else None


def wait_until_ready(
    llm,
    progress: Callable[[str], None] = print,
    max_wait: float | None = None,
    key: Callable[[float], str | None] = read_key,
    interactive: bool | None = None,
) -> bool:
    """Block until the LLM server answers; False if the user skips or time runs out.

    Retries every RETRY_SECONDS. In a terminal, Enter retries at once and "s"
    skips the LLM check (every flag is then kept). Without a terminal it gives
    up after UNATTENDED_WAIT_SECONDS unless ``max_wait`` says otherwise.
    """
    probe = getattr(llm, "probe", None)
    if probe is None or llm.skipped:
        return not getattr(llm, "skipped", False)
    reason = probe()
    if reason is None:
        return True
    if interactive is None:
        interactive = bool(sys.stdin and sys.stdin.isatty())
    if max_wait is None and not interactive:
        max_wait = UNATTENDED_WAIT_SECONDS
    progress(f"⚠ {llm.label} is not available: {reason}.")
    if interactive:
        progress(f"  Start it now. Retrying every {RETRY_SECONDS} s; press Enter to retry "
                 "now, or s and Enter to skip the LLM check (every flag is kept).")
    else:
        progress(f"  Start it now. Retrying every {RETRY_SECONDS} s for up to "
                 f"{max_wait / 60:g} min, then continuing without the LLM check.")
    started = time.monotonic()
    while True:
        if key(RETRY_SECONDS) == "s":
            progress("  Skipping the LLM check; every flag is kept.")
            llm.skipped = True
            return False
        reason = probe()
        if reason is None:
            progress(f"✓ {llm.label} is available, continuing.")
            return True
        waited = time.monotonic() - started
        if max_wait is not None and waited >= max_wait:
            progress(f"  Gave up after {int(waited) // 60}:{int(waited) % 60:02d}; "
                     "every flag is kept.")
            llm.skipped = True
            return False
        progress(f"  still not available ({reason}), waited {int(waited) // 60}:{int(waited) % 60:02d}")


def server_down(error: Exception) -> bool:
    """A refused or reset connection, not a slow or bad answer."""
    if isinstance(error, urllib.error.HTTPError):
        return error.code == 503
    if isinstance(error, urllib.error.URLError):
        return not isinstance(error.reason, TimeoutError)
    return isinstance(error, ConnectionError)


def ollama_ask(
    model: str, url: str = DEFAULT_URL, think: bool = False, timeout: float = 1800,
    num_ctx: int = 8192,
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
            "options": {"temperature": 0, "num_ctx": num_ctx},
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


def build_batch_prompt(sections: list[tuple[str, list[tuple[int, str, str]]]]) -> str:
    """Several turns in one prompt: ``sections`` holds (turn text, its spans).

    Ids run across all sections, and each span names its section. A single
    section gives exactly ``build_prompt``, so unbatched runs are unchanged.
    """
    if len(sections) == 1:
        return build_prompt(*sections[0])
    texts = "\n\n".join(f"Abschnitt {n}:\n{text}" for n, (text, _) in enumerate(sections, 1))
    listed = "\n".join(
        f'{id_}: "{span}" (Abschnitt {n}, vermutet: {category})'
        for n, (_, spans) in enumerate(sections, 1)
        for id_, span, category in spans
    )
    return f"{texts}\n\nMarkierungen:\n{listed}"


def plan_batches(
    by_turn: dict[int, list], turns, turns_per_call: int = 1,
    context: int = DEFAULT_CONTEXT, max_output: int | None = None,
) -> list[list[int]]:
    """Group consecutive flagged turns into calls of at most ``turns_per_call``.

    A batch also closes before its prompt plus expected answer would overflow
    ``context`` tokens, or its answer the server's ``max_output``. A turn is
    never split, so one oversized turn still gets its own call.
    """
    budget = context - len(SYSTEM_PROMPT) // CHARS_PER_TOKEN
    batches: list[list[int]] = []
    current: list[int] = []
    used = answer = 0
    for turn in sorted(by_turn):
        flags_here = len(by_turn[turn])
        cost = (len(turns[turn].text) + 30 * flags_here) // CHARS_PER_TOKEN
        reply = ANSWER_TOKENS_PER_FLAG * flags_here
        fits = (
            len(current) < turns_per_call
            and used + cost + answer + reply <= budget
            and (max_output is None or answer + reply <= max_output)
        )
        if current and not fits:
            batches.append(current)
            current, used, answer = [], 0, 0
        current.append(turn)
        used += cost
        answer += reply
    if current:
        batches.append(current)
    return batches


def check_flags(
    turns, flags, ask: Ask, progress: Callable[[str], None] = lambda _: None,
    wait: Callable[..., bool] = wait_until_ready,
    turns_per_call: int = 1, context: int = DEFAULT_CONTEXT,
):
    """Set ``verdict`` and ``reason`` on every flag.

    One LLM call per flagged turn, or per batch of up to ``turns_per_call``
    consecutive flagged turns packed to fit ``context`` tokens. Batching cuts
    the number of prompts the server reads, which is what a slow-prefill server
    spends most of its time on.

    With a ``LocalLLM``, waits for its server first, and again if it goes away
    mid-run (the failed call is then asked once more). If the wait is skipped,
    the remaining flags stay "unsure", which keeps them.
    """
    by_turn: dict[int, list] = {}
    for flag in flags:
        by_turn.setdefault(flag.turn, []).append(flag)
    batches = plan_batches(
        by_turn, turns, turns_per_call, context, getattr(ask, "max_output", None)
    )
    available = wait(ask, progress) if by_turn else True
    for done, batch in enumerate(batches, start=1):
        batch_flags = [flag for turn in batch for flag in by_turn[turn]]
        items = []
        if available:
            where = (f"turn {batch[0] + 1}" if len(batch) == 1
                     else f"turns {batch[0] + 1}-{batch[-1] + 1}")
            progress(f"Checking {where} ({done}/{len(batches)}, {len(batch_flags)} flags)")
            sections, next_id = [], 0
            for turn in batch:
                spans = [(next_id + i, flag.text, flag.category)
                         for i, flag in enumerate(by_turn[turn])]
                next_id += len(spans)
                sections.append((turns[turn].text, spans))
            prompt = build_batch_prompt(sections)
            for attempt in (1, 2):
                try:
                    items = ask(SYSTEM_PROMPT, prompt).get("items", [])
                    break
                except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                    if attempt == 1 and server_down(error) and hasattr(ask, "probe"):
                        available = wait(ask, progress)
                        if available:
                            continue
                    progress(f"  LLM failed on {where}, keeping its flags: {error}")
                    break
        answers = {item.get("id"): item for item in items if isinstance(item, dict)}
        for id_, flag in enumerate(batch_flags):
            answer = answers.get(id_, {})
            verdict = answer.get("verdict")
            flag.verdict = verdict if verdict in VERDICTS else "unsure"
            flag.reason = answer.get("reason") or None
    return flags


def keep(flag) -> bool:
    """Seeded names always stay; otherwise only a confident "not a name" drops a flag."""
    return flag.verdict != "not_name" or "seed" in flag.source.split("+")
