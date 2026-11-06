"""LLM check for deid_flag.py: drop flags that are clearly not names.

The detectors are tuned for recall and also flag job titles ("Rektor"),
generic nouns ("Schule", "Kanton") and the odd filler word. A local LLM reads
each turn with its flagged spans and answers, per span, ``name``,
``not_name`` or ``unsure``. Only ``not_name`` is dropped; seeded names are
always kept. Runs against a server on this machine only, so transcripts never
leave it.

Three backends are supported, picked by ``--llm-device`` and the model name
in ``--llm``:

- A model listed in pi's ``models.json`` (default ``swift-iq2_xs`` on the
  Strata local llama.cpp server) is asked over the OpenAI-compatible
  ``/chat/completions`` endpoint, using the endpoint, key and output cap
  already configured for pi.
- Any other name goes to a local Ollama server, as before.
- With ``--llm-device``, no server is involved: ``--llm`` names a directory
  holding an OpenVINO export, and the model runs inside this process on this
  machine's CPU, Intel iGPU (``GPU``) or NPU through openvino-genai. That is
  the backend for a machine with neither Strata nor Ollama, and it cannot be
  "not running", which is what the other two spend most of this module coping
  with.
"""

from __future__ import annotations

import json
import os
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

# In-process OpenVINO backend. "GPU" is the Intel iGPU; every OpenVINO export
# holds OPENVINO_MODEL_FILE, which is how a model directory is recognised.
OPENVINO_DEVICES = ("CPU", "GPU", "NPU")
OPENVINO_MODEL_FILE = "openvino_model.xml"
# Many OpenVINO repos are vision-language exports instead, which split the model
# into a language part plus vision encoders and need VLMPipeline, not the
# text-only LLMPipeline used here. Named so the error can say so.
OPENVINO_VLM_FILE = "openvino_language_model.xml"
# Output cap per call, and the budget plan_batches packs answers into: 2048
# tokens is about 50 verdicts, well above what one turn's flags need.
OPENVINO_MAX_TOKENS = 2048
# Compiled-model cache. The first iGPU compile of an LLM costs minutes, and
# without a cache that is paid on every run; TRANSCRIBE_GPU_CACHE_DIR is the
# same override xpu_runtime uses for the torch-side kernel cache.
OPENVINO_CACHE_DIR = Path.home() / ".cache" / "openvino-models"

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


def openvino_cache_dir() -> Path:
    """Where compiled models are cached, created if needed."""
    base = os.environ.get("TRANSCRIBE_GPU_CACHE_DIR")
    cache = (Path(base) / "openvino") if base else OPENVINO_CACHE_DIR
    cache.mkdir(parents=True, exist_ok=True)
    return cache


def openvino_devices() -> list[str]:
    """The OpenVINO devices on this machine, e.g. ``['CPU', 'GPU', 'NPU']``.

    Imported lazily: openvino only comes with ``uv sync`` on Windows, and the
    two server backends have to keep working without it.
    """
    try:
        import openvino
    except ImportError as error:
        raise ValueError(
            "openvino is not installed; `uv sync` installs it on Windows"
        ) from error
    return list(openvino.Core().available_devices)


def check_openvino_target(
    model_dir: Path, device: str, devices: Callable[[], list[str]] = openvino_devices
) -> tuple[Path, str]:
    """Validate an in-process target, returning the model directory and device.

    Both failures are setup mistakes rather than something that can appear
    later the way a stopped server can, so they are raised at startup instead
    of waited for: an unexported directory stays unexported, and a device this
    machine does not have will not turn up mid-run.
    """
    device = device.upper()
    if device not in OPENVINO_DEVICES:
        raise ValueError(
            f"--llm-device takes one of {', '.join(OPENVINO_DEVICES)}, not {device!r}"
        )
    if not (model_dir / OPENVINO_MODEL_FILE).is_file():
        if (model_dir / OPENVINO_VLM_FILE).is_file():
            raise ValueError(
                f"{model_dir} is a vision-language export ({OPENVINO_VLM_FILE}); this "
                f"check needs a text-only one holding {OPENVINO_MODEL_FILE}, such as "
                f"OpenVINO/Qwen3-4B-int4-ov"
            )
        raise ValueError(
            f"no {OPENVINO_MODEL_FILE} in {model_dir}: with --llm-device, --llm names a "
            f"directory holding an OpenVINO export (optimum-cli export openvino ...) or "
            f"a pre-converted model from huggingface.co/OpenVINO"
        )
    available = devices()
    # A multi-GPU box lists "GPU.0", "GPU.1"; plain "GPU" then means the first.
    if not any(d == device or d.startswith(f"{device}.") for d in available):
        raise ValueError(
            f"{device} is not available here; this machine has {', '.join(available)}"
        )
    return model_dir, device


def openvino_config(max_tokens: int = OPENVINO_MAX_TOKENS, schema: dict | None = None):
    """A greedy, JSON-schema constrained ``GenerationConfig``.

    Kept apart from the pipeline so the request shape can be checked without a
    model, the way ``strata_request_body`` is for the Strata path.
    """
    import openvino_genai

    config = openvino_genai.GenerationConfig()
    config.max_new_tokens = max_tokens
    # Deterministic: the same flag in the same context gets the same verdict.
    config.do_sample = False
    config.structured_output_config = openvino_genai.StructuredOutputConfig(
        json_schema=json.dumps(schema or RESPONSE_SCHEMA)
    )
    return config


def openvino_label(model_dir: Path) -> str:
    """A readable model name for progress lines.

    A Hugging Face snapshot directory is named after a commit hash, with the
    repo further up as ``models--Org--Name``; that is the part worth printing.
    """
    for part in (model_dir, *model_dir.parents):
        if part.name.startswith("models--"):
            return part.name.removeprefix("models--").replace("--", "/")
    return model_dir.name


def openvino_llm(
    model_dir: Path, device: str = "GPU", max_tokens: int = OPENVINO_MAX_TOKENS,
    context: int = DEFAULT_CONTEXT,
) -> LocalLLM:
    """A ``LocalLLM`` that runs the model in this process, with no server.

    ``device="GPU"`` puts it on the Intel iGPU. The weights load on the first
    call rather than here, so detection keeps the memory to itself and
    ``deid_flag.py`` can free the detectors before the model arrives.

    ``probe`` always answers "available": an in-process pipeline cannot be
    closed to free VRAM, which is the one thing the other two backends wait for.

    ``--llm-think`` does not reach this path. The answer is constrained to
    RESPONSE_SCHEMA as it is generated, so a reasoning model has nowhere to put
    its thoughts even when its own template asks for them.
    """
    model_dir, device = check_openvino_target(Path(model_dir), device)
    pipeline = config = None

    def ask(system: str, prompt: str) -> dict:
        nonlocal pipeline, config
        # At the top of the call, not inside the branch below: the import binds
        # a local name, so a branch-local import leaves it unbound on call two.
        import openvino_genai

        if pipeline is None:
            properties = {"CACHE_DIR": str(openvino_cache_dir())}
            if device == "NPU":
                # The NPU pipeline is static-shape: it wants the prompt and
                # answer sizes at compile time. Experimental; GPU is the path
                # that is measured.
                properties |= {"MAX_PROMPT_LEN": context, "MIN_RESPONSE_LEN": max_tokens}
            pipeline = openvino_genai.LLMPipeline(str(model_dir), device, **properties)
            # Built once with the pipeline: the config carries the JSON grammar,
            # and every call asks for the same schema.
            config = openvino_config(max_tokens)
        # A plain list of dicts is not converted for us; ChatHistory is what
        # makes the pipeline apply the model's own chat template, system role
        # included.
        history = openvino_genai.ChatHistory(
            [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        )
        answer = pipeline.generate(history, config)
        texts = getattr(answer, "texts", None)
        content = (texts[0] if texts else str(answer)).strip()
        if not content:
            raise ValueError("the model returned an empty answer")
        return json.loads(content)

    return LocalLLM(
        ask, lambda: None, f"{openvino_label(model_dir)} on {device} in this process",
        max_output=max_tokens,
    )


def make_ask(
    model: str, url: str, think: bool, context: int = DEFAULT_CONTEXT,
    device: str | None = None,
) -> LocalLLM:
    """Pick the backend: in-process OpenVINO if ``device`` is set, else a server.

    Without ``device``, ``model`` is a name that picks the server: a models.json
    endpoint when it is listed there, else Ollama. With ``device``, ``model`` is
    the directory of an OpenVINO export and nothing has to be running.

    ``context`` is the window Ollama is asked to allocate; Strata's is set on
    the server itself, and on the NPU it fixes the compiled prompt length.
    """
    if device:
        return openvino_llm(Path(model), device, context=context)
    target = resolve_model(model)
    if target is not None:
        headers = {"Authorization": f"Bearer {target['api_key']}"}
        return LocalLLM(
            strata_ask(model, think),
            lambda: http_probe(f"{target['base_url']}/models", headers),
            f"{model} at {target['base_url']}",
            max_output=target["max_tokens"],
        )
    # Say why a models.json model fell through to Ollama. Without this the run
    # reports it as an unavailable Ollama model and waits for a server that
    # could never have had it.
    missing = "" if PI_MODELS_PATH.exists() else f" ({PI_MODELS_PATH} does not exist)"
    return LocalLLM(
        ollama_ask(model, url, think, num_ctx=context),
        ollama_probe(url, model), f"Ollama {model} at {url}{missing}",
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
