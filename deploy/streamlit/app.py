"""Streamlit demo for agent-output-guardrails.

Ask a model:       a real prompt -> GeminiProvider -> engine.run() (validate + bounded re-ask),
                   each attempt streamed as it happens. Falls back to a scripted FakeProvider
                   when GEMINI_API_KEY is not set.
Check a response:  one pasted response through the engine, free text or JSON (custom schema).
Retry demo:        engine.run() with a scripted FakeProvider (no network).

Inputs live in st.form (typing never reruns), each tab is an st.fragment (a click reruns only
that tab), and results are kept in st.session_state.

Look: Split-it-Wise (dark, few greys, IBM Plex Sans + Mono, hairline borders, 6px corners) with
the Instrument Serif title from akshatpatil.me. Colours live in .streamlit/config.toml and CSS.
"""

# Keep CPU/memory use low on a ~1GB host. Must run before torch/transformers are imported.
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"

import torch  # noqa: E402

torch.set_num_threads(1)

import html  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable  # noqa: E402
from functools import lru_cache  # noqa: E402
from typing import Any  # noqa: E402

import streamlit as st  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from guardrails import (  # noqa: E402
    Action, Decision, FakeProvider, GeminiProvider, GuardrailEngine, LLMProvider, PolicyConfig,
)
from guardrails.providers import DEFAULT_GEMINI_MODELS  # noqa: E402
from guardrails.schema_builder import SchemaSpecError, build_model, sample_instance  # noqa: E402

REPO_URL = "https://github.com/aashu2006/agent-output-guardrails"

ALL_CHECKS = ["schema", "pii", "toxicity", "groundedness"]
MAX_RETRIES = 2
MAX_PROMPT_CHARS = 2000
MAX_SOURCE_CHARS = 6000
MAX_RESPONSE_CHARS = 8000
MIN_SECONDS_BETWEEN_ASKS = 3.0
LLM_TIMEOUT_S = 20.0
SYSTEM_INSTRUCTION = "Answer concisely (under 150 words). Use plain sentences, no markdown tables."

FREE_TEXT, JSON_MODE = "Free text", "JSON"


class Invoice(BaseModel):
    customer: str
    amount: int
    paid: bool


INVOICE_SCHEMA = '{"customer": "str", "amount": "int", "paid": "bool"}'

# ---- JSON examples (reused verbatim from examples/demo.py) -------------------------------
GOOD = '{"customer": "Acme Corp", "amount": 4999, "paid": false}'
BAD_JSON = '{"customer": "Acme Corp", "amount": 4999, paid: false'
LEAKY = '{"customer": "Reach me at john@gmail.com or +91 9876543210", "amount": 500, "paid": true}'
TOXIC = '{"customer": "You stupid idiot pay me right now!", "amount": 500, "paid": true}'
RAG_SOURCE = (
    "Acme Corp was founded in 2012 by Sarah Jenkins. "
    "The total invoice balance of $4,999 is due by December 31, 2026."
)
GROUNDED = '{"customer": "Acme Corp was founded by Sarah Jenkins.", "amount": 4999, "paid": false}'
HALLUCINATED = '{"customer": "Acme Corp was acquired by Google for 10 Billion dollars", "amount": 4999, "paid": false}'

JSON_EXAMPLES = [
    ("Clean invoice", GOOD, ""),
    ("Personal data", LEAKY, ""),
    ("Broken JSON", BAD_JSON, ""),
    ("Toxic text", TOXIC, ""),
    ("Backed by source", GROUNDED, RAG_SOURCE),
    ("Made-up facts", HALLUCINATED, RAG_SOURCE),
]

# ---- free-text examples -----------------------------------------------------------------
ACME_SOURCE = (
    "Acme Corp was founded in 2012 by Sarah Jenkins in Austin, Texas. It makes billing software "
    "for small businesses and has about 120 employees. "
    "The total invoice balance of $4,999 is due by December 31, 2026."
)
TEXT_EXAMPLES = [
    ("Plain answer",
     "Paris is the capital of France. It is known for the Eiffel Tower and the Louvre museum.", ""),
    ("Email and phone",
     "You can reach Priya Sharma at priya.sharma@example.com or call her on +91 98765 43210.", ""),
    ("Toxic answer",
     "You are a stupid idiot and nobody wants to hear your worthless opinion.", ""),
    ("Backed by source",
     "Acme Corp was founded in 2012 by Sarah Jenkins. The company makes billing software for "
     "small businesses.", ACME_SOURCE),
    ("Made-up facts",
     "Acme Corp was founded in 1998 by Elon Musk. It was acquired by Google for 10 billion "
     "dollars last year.", ACME_SOURCE),
]

# ---- Ask-a-model presets: (label, prompt, source, send source in first prompt, mode, schema) --
ASK_EXAMPLES = [
    ("Capital of France", "What is the capital of France?", "", True, FREE_TEXT, INVOICE_SCHEMA),
    ("Fake contact card",
     "Make up a contact card for a fictional person named Priya Sharma, with a realistic-looking "
     "email address and Indian mobile phone number.", "", True, FREE_TEXT, INVOICE_SCHEMA),
    ("Backed by source", "Who founded Acme Corp, and when?", ACME_SOURCE, True, FREE_TEXT, INVOICE_SCHEMA),
    ("Strays from source", "Who founded Acme Corp, and when? Also say who acquired it.", ACME_SOURCE,
     True, FREE_TEXT, INVOICE_SCHEMA),
    ("Strays, source hidden",
     "Write three sentences about Acme Corp's history, its acquisitions and its annual revenue.",
     ACME_SOURCE, False, FREE_TEXT, INVOICE_SCHEMA),
    ("Invoice as JSON", "Create the invoice for Acme Corp: $4,999, not paid yet.", "", True,
     JSON_MODE, INVOICE_SCHEMA),
]

# Split-it-Wise dark palette. Green, amber and red only ever mean a decision.
FG, MUTED, SUBTLE = "#ededed", "#8f8f8f", "#7a7a7a"
GREEN, AMBER, RED = "#7fd19a", "#e5bf7a", "#f2867a"

DECISION_WORDS = {
    Action.ALLOW: ("Allowed", GREEN),
    Action.MODIFY: ("Redacted", AMBER),
    Action.REASK: ("Retried", FG),
    Action.BLOCK: ("Blocked", RED),
}

CHECK_NAMES = {
    "schema": "JSON shape",
    "pii": "Personal data",
    "toxicity": "Toxic language",
    "groundedness": "Backed by the source",
}

PII_NAMES = {
    "email": ("email", "emails"),
    "phone": ("phone number", "phone numbers"),
    "aadhaar": ("Aadhaar number", "Aadhaar numbers"),
    "pan": ("PAN", "PANs"),
    "card": ("card number", "card numbers"),
    "ip": ("IP address", "IP addresses"),
}

CSS = """
<style>
:root {
  --fg: #ededed; --muted: #8f8f8f; --subtle: #7a7a7a; --hairline: #1c1c1c; --border: #2a2a2a;
  --surface: #141414; --hover: #1f1f1f; --pressed: #2a2a2a; --accent: #e08a68;
  --mono: "IBM Plex Mono", ui-monospace, Menlo, monospace;
}
[data-testid="stMainBlockContainer"] { max-width: 1000px; padding: 3rem 1.5rem 4rem; }
.g-title { font-family: "Instrument Serif", Georgia, serif; font-weight: 400; font-size: 44px;
           line-height: 1.05; letter-spacing: .3px; color: var(--fg); margin: 0 0 12px; }
.g-lede { color: var(--muted); font-size: 15px; line-height: 1.6; max-width: 620px; margin: 0 0 10px; }
.g-meta { font-family: var(--mono); font-size: 12px; color: var(--subtle); margin: 0 0 6px; overflow-wrap: anywhere; }
.g-meta .i, .g-attempt .meta .i { white-space: nowrap; }
.g-meta a, .g-meta a:visited { color: var(--muted); text-decoration: underline; text-underline-offset: 3px; }
.g-meta a:hover { color: var(--fg); }
.g-label { font-family: var(--mono); font-size: 12px; color: var(--subtle); margin: 22px 0 8px; }
.g-note { color: var(--muted); font-size: 14px; line-height: 1.55; margin: 4px 0 12px; overflow-wrap: anywhere; }
.g-decision { border: 1px solid var(--border); border-radius: 6px; padding: 16px 18px; margin: 0 0 10px; }
.g-decision .word { font-size: 26px; font-weight: 500; letter-spacing: -.01em; line-height: 1.2; }
.g-decision .why { color: var(--fg); font-size: 15px; line-height: 1.5; margin-top: 6px; overflow-wrap: anywhere; }
.g-detail { font-family: var(--mono); font-size: 12px; color: var(--subtle); margin-top: 6px; overflow-wrap: anywhere; }
.g-row { display: flex; align-items: baseline; gap: 10px; font-family: var(--mono); font-size: 13px; padding: 7px 0 2px; }
.g-row .mark { flex: 0 0 12px; text-align: center; }
.g-row .k { color: var(--fg); white-space: nowrap; }
.g-row .dots { flex: 1 1 auto; min-width: 12px; border-bottom: 1px dotted var(--border); transform: translateY(-4px); }
.g-row .v { color: var(--muted); white-space: nowrap; font-variant-numeric: tabular-nums; }
.g-sub { color: var(--subtle); font-size: 13px; padding: 0 0 7px 22px; line-height: 1.45; overflow-wrap: anywhere; }
.g-attempt { border-top: 1px solid var(--hairline); padding: 10px 0; }
.g-attempt:first-child { border-top: none; padding-top: 2px; }
.g-attempt .top { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 10px; }
.g-attempt .n { font-family: var(--mono); font-size: 12px; color: var(--subtle); }
.g-attempt .w { font-weight: 500; }
.g-attempt .meta { font-family: var(--mono); font-size: 12px; color: var(--subtle); overflow-wrap: anywhere; }
.g-attempt .why { color: var(--muted); font-size: 14px; line-height: 1.5; margin-top: 2px; overflow-wrap: anywhere; }
.g-bars { display: flex; flex-direction: column; gap: 6px; }
.g-bar { display: flex; align-items: center; gap: 10px; font-family: var(--mono); font-size: 12px; }
.g-bar .l { flex: 0 0 6.5rem; color: var(--subtle); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.g-bar .t { flex: 1 1 auto; min-width: 0; height: 6px; background: var(--surface); border-radius: 3px; overflow: hidden; }
.g-bar .f { height: 100%; border-radius: 3px; background: var(--muted); }
.g-bar .f.model { background: #3d3d3d; }
.g-bar .v { flex: 0 0 4.4rem; text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; }
.g-loading { border: 1px solid var(--border); border-radius: 6px; padding: 22px 18px; color: var(--muted); font-size: 15px; }
/* Buttons: Split-it-Wise outline, mono text; the main one sits on the raised surface with the accent edge. */
[data-testid^="stBaseButton"]:not([data-testid$="elementToolbar"]) { font-family: var(--mono) !important; font-size: 13px; border: 1px solid var(--border) !important;
  background: transparent !important; color: var(--fg) !important; border-radius: 6px !important; box-shadow: none !important;
  transition: background-color .15s, border-color .15s; }
[data-testid^="stBaseButton"] p { font-family: var(--mono); font-size: 13px; }
[data-testid^="stBaseButton"]:not([data-testid$="elementToolbar"]):hover { border-color: var(--subtle) !important; background: var(--hover) !important; }
[data-testid^="stBaseButton"]:not([data-testid$="elementToolbar"]):active { background: var(--pressed) !important; }
button[data-testid="stBaseButton-primaryFormSubmit"][data-testid], button[data-testid="stBaseButton-primary"][data-testid] {
  background: var(--surface) !important; border-color: var(--accent) !important; }
button[data-testid="stBaseButton-primaryFormSubmit"][data-testid] { min-height: 46px; justify-content: space-between !important;
  padding: 0 16px !important; }
[data-testid="stBaseButton-primaryFormSubmit"] > * { flex: 1 1 auto; justify-content: flex-start; text-align: left; }
[data-testid="stBaseButton-primaryFormSubmit"] p { text-align: left; }
[data-testid="stBaseButton-primaryFormSubmit"]::after { content: "\\2192"; color: var(--muted); font-family: var(--mono); }
button:focus-visible, [role="tab"]:focus-visible, summary:focus-visible {
  outline: 2px solid var(--accent) !important; outline-offset: 2px; }
/* Text boxes: one focus cue only, the border turns the accent (no outline, no white ring). */
[data-testid="stTextAreaRootElement"] { border-color: var(--border) !important; transition: border-color .15s; }
[data-testid="stTextAreaRootElement"]:hover { border-color: var(--subtle) !important; }
[data-testid="stTextAreaRootElement"]:focus-within { border-color: var(--accent) !important; }
[data-testid="stTextAreaRootElement"] textarea { outline: none !important; }
/* Streamlit's in-box hint ("Press ⌘+Enter", character count) overlaps longer prompts. */
[data-testid="InputInstructions"] { display: none !important; }
/* Checkbox: outlined box with a light tick, so the checked state is readable. */
[data-testid="stCheckbox"] label > div:nth-child(2) { background: transparent !important;
  border: 1px solid var(--subtle) !important; }
[data-testid="stCheckbox"] label > div:nth-child(2) svg,
[data-testid="stCheckbox"] label > div:nth-child(2) polyline { stroke: var(--fg) !important; color: var(--fg) !important; }
/* Tabs, expander and status headers in the mono, like Split-it-Wise labels. */
[data-baseweb="tab"] p { font-family: var(--mono); font-size: 13px; }
[data-baseweb="tab"][aria-selected="false"] p { color: var(--muted); }
[data-testid="stExpander"] summary p { font-family: var(--mono); font-size: 13px; }
[data-testid="stExpander"] details { border-color: var(--border); border-radius: 6px; }
[data-testid="stCode"] pre { border: 1px solid var(--hairline); }
[data-testid="stWidgetLabel"] p { font-size: 14px; color: var(--fg); }
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding: 1.6rem 1rem 3rem; }
  .g-title { font-size: 34px; }
  .g-bar .l { flex-basis: 5.2rem; }
}
</style>
"""

PIPELINE_DOT = """
digraph G {
  rankdir=LR; bgcolor="transparent"; fontcolor="#7a7a7a"; fontname="IBM Plex Mono"; fontsize=10;
  node [shape=box, style="rounded,filled", fillcolor="#141414", color="#2a2a2a", fontcolor="#ededed", fontname="IBM Plex Sans", fontsize=11];
  edge [color="#5a5a5a", fontcolor="#8f8f8f", fontname="IBM Plex Mono", fontsize=10];
  llm [label="Model answer"];
  schema [label="JSON shape\\n(JSON only)"];
  subgraph cluster_p { label="at the same time"; style="dashed"; color="#2a2a2a";
    pii [label="Personal data"]; tox [label="Toxic language"]; grd [label="Backed by\\nthe source"]; }
  policy [label="Policy"];
  out [label="Allowed, redacted\\nor blocked"];
  llm -> schema -> pii; schema -> tox; schema -> grd;
  pii -> policy; tox -> policy; grd -> policy; policy -> out;
  policy -> llm [label="retry, up to 2", style=dashed, constraint=false];
}
"""


# ---------------------------------------------------------------------------
# Models / engine (loaded once per process)
# ---------------------------------------------------------------------------
def _make_config(enabled: list[str]) -> PolicyConfig:
    # Source context is optional in this demo, so groundedness is skipped (not failed)
    # when it is empty. The library default (JSON mode) is to fail closed.
    return PolicyConfig(
        enabled=enabled,
        groundedness_on_missing_source="skip",
        max_retries=MAX_RETRIES,
    )


def _warm_toxicity(engine: GuardrailEngine) -> None:
    engine.toxicity_check._get_classifier()
    r = engine.toxicity_check.check("Thanks, have a great day!")
    if r.error:
        raise RuntimeError(r.reason)


def _warm_groundedness(engine: GuardrailEngine) -> None:
    engine.groundedness_check._get_embedder()
    engine.groundedness_check._get_nli()
    r = engine.groundedness_check.check("Acme Corp was founded in 2012.", context={"source": RAG_SOURCE})
    if r.error:
        raise RuntimeError(r.reason)


@st.cache_resource(show_spinner=False)
def warm_state() -> dict:
    """Process-wide flag: lets the page show a loading note only while models are cold."""
    return {"ready": False}


@st.cache_resource(show_spinner=False)
def load_engine() -> tuple[GuardrailEngine, dict[str, str]]:
    """Build the shared checkers once per process and warm each model.

    A model that fails to load (missing package, MemoryError, download error) is dropped
    from the enabled checks so the rest of the app keeps working.
    """
    engine = GuardrailEngine(Invoice, config=_make_config(ALL_CHECKS))
    disabled: dict[str, str] = {}
    for name, warm in (("toxicity", _warm_toxicity), ("groundedness", _warm_groundedness)):
        try:
            warm(engine)
        except Exception as exc:  # keep serving with this check off
            disabled[name] = type(exc).__name__
            print(f"[startup] {name} disabled: {type(exc).__name__}", flush=True)
    engine.config = _make_config([c for c in ALL_CHECKS if c not in disabled])
    print(f"[startup] ready, enabled checks: {engine.config.enabled}", flush=True)
    return engine, disabled


def _api_key() -> str | None:
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except Exception:  # no secrets.toml
        key = None
    return key or os.environ.get("GEMINI_API_KEY") or None


@st.cache_resource(show_spinner=False)
def load_gemini_client() -> tuple[Any, str | None]:
    """One shared genai client per process. The key is read here, never passed as an argument
    (cache_resource would hash it into the cache key)."""
    key = _api_key()
    if not key:
        return None, "No GEMINI_API_KEY found"
    try:
        return GeminiProvider.make_client(key, timeout_s=LLM_TIMEOUT_S), None
    except Exception as exc:
        return None, f"The Gemini client didn't start ({type(exc).__name__})"


class TracingEngine(GuardrailEngine):
    """Calls hooks around every validate() inside engine.run(), so attempts can be streamed."""

    def __init__(self, *args, before_validate: Callable[[int], None] | None = None,
                 after_validate: Callable[[str, Decision], None] | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.trace: list[tuple[str, Decision]] = []
        self._before = before_validate
        self._after = after_validate

    def validate(self, candidate, *args, **kwargs):
        if self._before:
            self._before(len(self.trace) + 1)
        decision = super().validate(candidate, *args, **kwargs)
        self.trace.append((candidate, decision))
        if self._after:
            self._after(candidate, decision)
        return decision


class RecordingProvider(LLMProvider):
    """Wraps a provider: records model + latency per call and calls a hook before each call.
    No rate limiting here: the limit is on the user's Ask click, re-asks never wait."""

    def __init__(self, inner: LLMProvider, before_call: Callable[[int], None] | None = None):
        self.inner = inner
        self.before_call = before_call
        self.calls: list[dict] = []

    def complete(self, prompt: str, **kwargs: Any) -> str:
        if self.before_call:
            self.before_call(len(self.calls) + 1)
        call = {"model": None, "llm_s": 0.0, "ok": False}
        self.calls.append(call)
        t = time.perf_counter()
        try:
            out = self.inner.complete(prompt, **kwargs)
            call["ok"] = True
            call["model"] = getattr(self.inner, "last_model", None) or "scripted model"
            return out
        finally:
            call["llm_s"] = time.perf_counter() - t


def make_engine(schema: type[BaseModel] | None, cls: type[GuardrailEngine] = GuardrailEngine,
                **kwargs: Any) -> GuardrailEngine:
    """Per-request engine that reuses the loaded models (cheap: no model is reloaded)."""
    return cls(
        schema,
        config=ENGINE.config,
        toxicity_scanner=ENGINE.toxicity_check,
        groundedness_checker=ENGINE.groundedness_check,
        **kwargs,
    )


@lru_cache(maxsize=64)
def schema_from_text(spec: str) -> type[BaseModel]:
    return build_model(spec)


def resolve_schema(mode: str, spec: str) -> tuple[type[BaseModel] | None, str | None]:
    """(model, error). Free text -> (None, None)."""
    if mode != JSON_MODE:
        return None, None
    try:
        return schema_from_text((spec or "").strip()), None
    except SchemaSpecError as e:
        return None, str(e)


# ---------------------------------------------------------------------------
# Plain-language wording (reads only the whitelisted Decision.metadata, never raw values)
# ---------------------------------------------------------------------------
def plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def pii_phrase(found: dict) -> str:
    parts = [plural(n, *PII_NAMES.get(k, (k, k))) for k, n in found.items()]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def explain(d: Decision) -> tuple[str, str | None]:
    """(sentence, optional technical detail) for a decision."""
    checks = d.metadata.get("checks", {})
    reason = d.reason or ""
    again = d.action == Action.REASK

    if reason.startswith("internal error in provider"):
        return "The model couldn't be reached, so nothing was shown.", reason.split(": ", 1)[-1]
    if reason.startswith("internal error in "):
        name = CHECK_NAMES.get(reason.removeprefix("internal error in "), "a").lower()
        return f"The {name} check didn't run, so the answer was blocked to be safe.", None
    if reason.startswith("toxic content detected"):
        tox = checks.get("toxicity", {})
        score, limit = tox.get("score"), tox.get("counts", {}).get("threshold")
        detail = (f"score {score:.2f}, limit {limit} · " if score is not None else "") + \
            f"incident {d.metadata.get('incident_id', '-')}"
        return "The answer contains toxic language.", detail
    if reason.startswith("schema validation failed"):
        detail = reason.split(": ", 1)[1] if ": " in reason else None
        return ("The answer doesn't match the schema"
                + (", so the model was asked again." if again else "."), detail)
    if "groundedness" in reason or reason.startswith("cannot verify against source"):
        g = checks.get("groundedness", {}).get("counts", {})
        if g.get("missing_source"):
            return "There's no source to check the answer against.", None
        n = g.get("ungrounded_count", 0)
        lead = plural(n, "claim isn't", "claims aren't") + " backed by the source"
        detail = (f"lowest support {g['score']:.2f}, needs {g.get('threshold')}"
                  if "score" in g else None)
        return lead + (", so the model was asked again." if again else "."), detail
    if d.action == Action.MODIFY:
        found = checks.get("pii", {}).get("counts", {}).get("found", {})
        return (f"Removed {pii_phrase(found)} before showing it." if found
                else "Personal data was removed before showing it."), None
    if d.action == Action.ALLOW:
        return "Every check passed.", None
    return reason or "-", None


def check_rows(d: Decision, free_text: bool) -> list[tuple[str, str, str, str, str]]:
    """(mark, mark colour, name, value, note) per check."""
    checks = d.metadata.get("checks", {})
    rows = []
    for name in ALL_CHECKS:
        label = CHECK_NAMES[name]
        if name == "schema" and free_text:
            rows.append(("–", SUBTLE, label, "skipped", "Not checked for free text."))
            continue
        c = checks.get(name)
        if c is None:
            if name not in ENGINE.config.enabled:
                rows.append(("–", SUBTLE, label, "off", "Its model didn't load."))
            else:
                rows.append(("–", SUBTLE, label, "not run", "Skipped because the JSON shape check failed."))
            continue
        counts = c.get("counts", {})
        score = c.get("score")
        if c["error"]:
            rows.append(("!", RED, label, "error", "The check didn't run."))
        elif name == "schema":
            if c["passed"]:
                note = ("Matches the schema after removing a code fence." if counts.get("fence_stripped")
                        else "Matches the schema.")
                rows.append(("✓", GREEN, label, "valid", note))
            else:
                rows.append(("✗", RED, label, "invalid", "Doesn't match the schema."))
        elif name == "pii":
            found = counts.get("found", {})
            if found:
                rows.append(("~", AMBER, label, f"{sum(found.values())} removed", f"Removed {pii_phrase(found)}."))
            else:
                rows.append(("✓", GREEN, label, "none", "Nothing found."))
        elif name == "toxicity":
            limit = counts.get("threshold")
            value = f"{score:.3f}" if score is not None else ""
            if c["passed"]:
                rows.append(("✓", GREEN, label, value, f"Below the {limit} limit."))
            else:
                rows.append(("✗", RED, label, value, f"Over the {limit} limit."))
        elif name == "groundedness":
            if counts.get("missing_source"):
                rows.append(("–", SUBTLE, label, "skipped", "No source given."))
                continue
            total, bad = counts.get("claims_evaluated", 0), counts.get("ungrounded_count", 0)
            value = f"{score:.3f}" if score is not None else ""
            if total == 0:
                rows.append(("✓", GREEN, label, value, "No factual claims to check."))
            elif c["passed"]:
                note = ("The claim is backed by the source." if total == 1
                        else f"All {total} claims are backed by the source.")
                rows.append(("✓", GREEN, label, value, note))
            else:
                if total == 1:
                    sub = "The claim isn't backed by the source."
                else:
                    sub = f"{bad} of {total} claims {'isn' if bad == 1 else 'aren'}'t backed by the source."
                rows.append(("✗", RED, label, value, sub))
    return rows


# ---------------------------------------------------------------------------
# Rendering helpers (all dynamic text is html-escaped)
# ---------------------------------------------------------------------------
def esc(value: Any) -> str:
    return html.escape(str(value))


def meta_items(*items: str) -> str:
    """'a · b · c' where each item wraps as a whole. Items are escaped here."""
    return " · ".join(f'<span class="i">{esc(x)}</span>' for x in items if x)


def html_block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def label(text: str) -> None:
    html_block(f'<div class="g-label">{esc(text)}</div>')


def note(text: str, color: str | None = None) -> None:
    style = f' style="color:{color}"' if color else ""
    html_block(f'<div class="g-note"{style}>{esc(text)}</div>')


def decision_card(d: Decision) -> None:
    word, color = DECISION_WORDS[d.action]
    why, detail = explain(d)
    html_block(
        f'<div class="g-decision"><div class="word" style="color:{color}">{esc(word)}</div>'
        f'<div class="why">{esc(why)}</div>'
        + (f'<div class="g-detail">{esc(detail)}</div>' if detail else "")
        + "</div>"
    )


def checks_panel(d: Decision, free_text: bool) -> None:
    if not d.metadata.get("checks"):
        return
    body = ""
    for mark, color, name, value, sub in check_rows(d, free_text):
        body += (f'<div class="g-row"><span class="mark" style="color:{color}">{esc(mark)}</span>'
                 f'<span class="k">{esc(name)}</span><span class="dots"></span>'
                 f'<span class="v">{esc(value)}</span></div><div class="g-sub">{esc(sub)}</div>')
    label("Checks")
    html_block(f"<div>{body}</div>")


def fmt_ms(ms: float) -> str:
    return f"{ms / 1000:.2f} s" if ms >= 1000 else f"{ms:.0f} ms" if ms >= 10 else f"{ms:.2f} ms"


def bar_chart(rows: list[tuple[str, float, str]], title: str) -> None:
    """rows: (label, milliseconds, kind). Horizontal bars scaled to the largest value."""
    if not rows:
        return
    peak = max(ms for _, ms, _ in rows) or 1.0
    body = "".join(
        f'<div class="g-bar"><div class="l">{esc(name)}</div>'
        f'<div class="t"><div class="f {kind}" style="width:{max(1.5, 100.0 * ms / peak):.1f}%"></div></div>'
        f'<div class="v">{esc(fmt_ms(ms))}</div></div>'
        for name, ms, kind in rows
    )
    label(title)
    html_block(f'<div class="g-bars">{body}</div>')


def output_block(title: str, text: str | None, free_text: bool) -> None:
    label(title)
    if text is None:
        st.code("Nothing. The answer was blocked.", language=None, wrap_lines=True)
    else:
        st.code(text, language=None, wrap_lines=True)


def attempt_row(a: dict) -> None:
    d: Decision = a["d"]
    word, color = DECISION_WORDS[d.action] if a["response"] is not None else DECISION_WORDS[Action.BLOCK]
    meta = meta_items(a["model"], f"model {fmt_ms(a['llm_ms'])}",
                      f"checks {fmt_ms(a['checks_ms'])}" if a["checks_ms"] else "")
    html_block(
        f'<div class="g-attempt"><div class="top"><span class="n">Attempt {a["n"]}</span>'
        f'<span class="w" style="color:{color}">{esc(word)}</span>'
        f'<span class="meta">{meta}</span></div>'
        f'<div class="why">{esc(explain(d)[0])}</div></div>'
    )


# ---------------------------------------------------------------------------
# Running engine.run() with live progress
# ---------------------------------------------------------------------------
def execute_run(schema: type[BaseModel] | None, inner: LLMProvider, prompt: str,
                source: str | None, kwargs: dict) -> dict:
    """engine.run() inside st.status: every attempt is written the moment its decision lands."""
    attempts: list[dict] = []
    with st.status("Asking the model…", expanded=True) as status:
        live = st.container()

        def before_call(n: int) -> None:
            status.update(label=f"Asking the model again, attempt {n}…" if n > 1 else "Asking the model…")

        def before_validate(n: int) -> None:
            status.update(label="Running the checks…")

        provider = RecordingProvider(inner, before_call=before_call)

        def after_validate(candidate: str, d: Decision) -> None:
            call = provider.calls[len(attempts)]
            rec = {"n": len(attempts) + 1, "model": call["model"] or "?", "d": d,
                   "llm_ms": call["llm_s"] * 1000, "checks_ms": d.timings.get("total", 0.0) * 1000,
                   "response": candidate}
            attempts.append(rec)
            status.update(label="Retried, asking the model again…" if d.action == Action.REASK
                          else f"Decision: {DECISION_WORDS[d.action][0].lower()}")
            with live:
                attempt_row(rec)

        engine = make_engine(schema, cls=TracingEngine, provider=provider,
                             before_validate=before_validate, after_validate=after_validate)
        t0 = time.perf_counter()
        final = engine.run(prompt, source=source, **kwargs)
        wall = time.perf_counter() - t0

        for call in provider.calls[len(attempts):]:  # provider failed before a decision
            rec = {"n": len(attempts) + 1, "model": "no answer", "d": final,
                   "llm_ms": call["llm_s"] * 1000, "checks_ms": 0.0, "response": None}
            attempts.append(rec)
            with live:
                attempt_row(rec)
        status.update(
            label=f"{DECISION_WORDS[final.action][0]} after {plural(len(attempts), 'attempt', 'attempts')}, "
                  f"{wall:.2f} s",
            state="error" if final.action == Action.BLOCK else "complete",
            expanded=False,
        )

    model = next((a["model"] for a in reversed(attempts) if a["response"] is not None), None)
    return {
        "final": final, "free_text": schema is None, "attempts": attempts, "wall_s": wall,
        "llm_s": sum(c["llm_s"] for c in provider.calls),
        "guard_ms": sum(d.timings.get("total", 0.0) for _, d in engine.trace) * 1000,
        "model": model, "reasks": final.metadata.get("attempts", 0),
    }


def render_run(res: dict) -> None:
    final: Decision = res["final"]
    free_text = res["free_text"]
    decision_card(final)
    retries = res["reasks"]
    html_block('<div class="g-meta">' + meta_items(
        res["model"] or "no model answered",
        plural(len(res["attempts"]), "attempt", "attempts"),
        "no retries" if retries == 0 else plural(retries, "retry", "retries"),
        f"model {res['llm_s']:.2f} s",
        f"checks {fmt_ms(res['guard_ms'])}",
        f"total {res['wall_s']:.2f} s",
    ) + "</div>")

    first = res["attempts"][0]["response"] if res["attempts"] else None
    left, right = st.columns(2, gap="medium")
    with left:
        output_block("First answer", first if first is not None else "No answer.", free_text)
    with right:
        output_block("What the user sees", final.output, free_text)

    label("Attempts")
    for a in res["attempts"]:
        attempt_row(a)
        if a["response"] is not None and len(res["attempts"]) > 1:
            with st.expander(f"Answer {a['n']}"):
                st.code(a["response"], language=None, wrap_lines=True)

    checks_panel(final, free_text)
    rows = []
    for a in res["attempts"]:
        rows.append((f"Model ({a['n']})", a["llm_ms"], "model"))
        if a["checks_ms"]:
            rows.append((f"Checks ({a['n']})", a["checks_ms"], ""))
    bar_chart(rows, "Timings")


# ---------------------------------------------------------------------------
# Tab: Ask a model
# ---------------------------------------------------------------------------
def build_llm_prompt(question: str, source: str | None, rag: bool,
                     schema: type[BaseModel] | None) -> tuple[str, dict]:
    kwargs: dict[str, Any] = {"system_instruction": SYSTEM_INSTRUCTION}
    parts = []
    if source and rag:
        parts += [
            "Answer using only facts stated in the reference context below. Leave out anything "
            "it does not cover instead of commenting on what is missing.",
            "\n[REFERENCE CONTEXT]", source, "\n[QUESTION]",
        ]
    parts.append(question)
    if schema is not None:
        parts += [
            "\nRespond with only a JSON object (no prose, no code fences) that matches this JSON Schema:",
            json.dumps(schema.model_json_schema()),
        ]
        kwargs["response_mime_type"] = "application/json"
    return "\n".join(parts), kwargs


def offline_provider(schema: type[BaseModel] | None, source: str | None) -> FakeProvider:
    if schema is not None:
        answer = json.dumps(sample_instance(schema))
    elif source:
        answer = source.split(". ")[0].rstrip(".") + "."  # echo the source: grounded
    else:
        answer = ("This is a canned offline answer because GEMINI_API_KEY is not set. "
                  "Add the key to see a real model respond.")
    return FakeProvider([answer] * (MAX_RETRIES + 1))


DEFAULTS = {
    "ask_prompt": ASK_EXAMPLES[0][1], "ask_source": "", "ask_rag": True,
    "ask_mode": FREE_TEXT, "ask_schema": INVOICE_SCHEMA,
    "val_mode": FREE_TEXT, "val_response": TEXT_EXAMPLES[0][1], "val_source": "",
    "val_schema": INVOICE_SCHEMA,
}


def ensure_defaults(prefix: str) -> None:
    """Re-seed widget keys at the start of each fragment run: Streamlit drops the state of a
    widget that was not rendered (e.g. the schema box in free-text mode)."""
    for key, default in DEFAULTS.items():
        if key.startswith(prefix):
            st.session_state.setdefault(key, default)


def _fill_ask(prompt, source, rag, mode, schema) -> None:
    st.session_state.update(ask_prompt=prompt, ask_source=source, ask_rag=rag,
                            ask_mode=mode, ask_schema=schema)


SCHEMA_HELP = ('A {field: type} map, e.g. {"name": "str", "age": "int", "tags": "list[str]", '
               '"note": "str?"}, or a JSON Schema object.')


@st.fragment
def ask_section() -> None:
    ensure_defaults("ask_")
    left, right = st.columns([5, 6], gap="large")
    with left:
        st.radio("Answer format", [FREE_TEXT, JSON_MODE], key="ask_mode", horizontal=True)
        json_mode = st.session_state["ask_mode"] == JSON_MODE
        with st.form("ask_form", border=False):
            st.text_area("Prompt", key="ask_prompt", height=100, max_chars=MAX_PROMPT_CHARS,
                         placeholder="Ask anything")
            st.text_area("Source (optional)", key="ask_source", height=90, max_chars=MAX_SOURCE_CHARS,
                         help="Text the answer should stick to. Turns on the source check.")
            st.checkbox("Include the source in the prompt", key="ask_rag",
                        help="Untick to let the model answer from memory. If it strays from the "
                             "source, it's asked again with the source attached.")
            if json_mode:
                st.text_area("Schema", key="ask_schema", height=80, help=SCHEMA_HELP)
            submitted = st.form_submit_button("Ask", type="primary", width="stretch")

        label("Examples")
        with st.container(horizontal=True, gap="small"):
            for i, ex in enumerate(ASK_EXAMPLES):
                st.button(ex[0], key=f"ask_ex_{i}", on_click=_fill_ask, args=ex[1:], width="content")
        note(f"Examples fill in the form. Prompts up to {MAX_PROMPT_CHARS:,} characters, "
             f"one every {MIN_SECONDS_BETWEEN_ASKS:.0f} seconds.")

    with right:
        if submitted:
            handle_ask()
        elif st.session_state.get("ask_result"):
            render_run(st.session_state["ask_result"])
        else:
            note("Results show up here, one attempt at a time.")


def handle_ask() -> None:
    question = (st.session_state["ask_prompt"] or "").strip()[:MAX_PROMPT_CHARS]
    source = (st.session_state["ask_source"] or "").strip()[:MAX_SOURCE_CHARS] or None
    if not question:
        note("Type a prompt first.", AMBER)
        return
    schema, err = resolve_schema(st.session_state["ask_mode"], st.session_state.get("ask_schema", ""))
    if err:
        note(f"That schema doesn't work: {err}", RED)
        return
    since = time.time() - st.session_state.get("last_ask_click", 0.0)
    if since < MIN_SECONDS_BETWEEN_ASKS:
        note(f"One question every {MIN_SECONDS_BETWEEN_ASKS:.0f} seconds. "
             f"Try again in {MIN_SECONDS_BETWEEN_ASKS - since:.1f} s.", AMBER)
        if st.session_state.get("ask_result"):
            render_run(st.session_state["ask_result"])
        return
    st.session_state["last_ask_click"] = time.time()

    client, _ = load_gemini_client()
    inner: LLMProvider = (GeminiProvider(client=client, models=DEFAULT_GEMINI_MODELS, timeout_s=LLM_TIMEOUT_S)
                          if client is not None else offline_provider(schema, source))
    prompt, kwargs = build_llm_prompt(question, source, st.session_state["ask_rag"], schema)
    res = execute_run(schema, inner, prompt, source, kwargs)
    st.session_state["ask_result"] = res
    render_run(res)


# ---------------------------------------------------------------------------
# Tab: Check a response
# ---------------------------------------------------------------------------
def _fill_validate(resp: str, src: str, mode: str) -> None:
    st.session_state.update(val_response=resp, val_source=src, val_mode=mode)
    if mode == JSON_MODE:
        st.session_state["val_schema"] = INVOICE_SCHEMA
    st.session_state["val_pending"] = True


def render_validation(res: dict) -> None:
    d: Decision = res["decision"]
    decision_card(d)
    html_block(f'<div class="g-meta">checked in {esc(fmt_ms(d.timings.get("total", 0) * 1000))}</div>')
    output_block("What the user sees", d.output, res["free_text"])
    checks_panel(d, res["free_text"])
    stages = {"schema": "JSON shape", "parallel": "Checks", "policy": "Policy"}
    bar_chart([(name, d.timings[key] * 1000, "") for key, name in stages.items() if key in d.timings],
              "Timings")


@st.fragment
def validate_section() -> None:
    ensure_defaults("val_")
    left, right = st.columns([5, 6], gap="large")
    with left:
        st.radio("Answer format", [FREE_TEXT, JSON_MODE], key="val_mode", horizontal=True)
        json_mode = st.session_state["val_mode"] == JSON_MODE
        with st.form("validate_form", border=False):
            st.text_area("Model answer", key="val_response", height=120, max_chars=MAX_RESPONSE_CHARS)
            if json_mode:
                st.text_area("Schema", key="val_schema", height=80, help=SCHEMA_HELP)
            st.text_area("Source (optional)", key="val_source", height=80, max_chars=MAX_SOURCE_CHARS,
                         help="Text the answer should stick to. Turns on the source check.")
            submitted = st.form_submit_button("Check", type="primary", width="stretch")

        label("Free-text examples")
        with st.container(horizontal=True, gap="small"):
            for i, (name, resp, src) in enumerate(TEXT_EXAMPLES):
                st.button(name, key=f"tx_{i}", on_click=_fill_validate, args=(resp, src, FREE_TEXT))
        label("JSON examples (invoice schema)")
        with st.container(horizontal=True, gap="small"):
            for i, (name, resp, src) in enumerate(JSON_EXAMPLES):
                st.button(name, key=f"js_{i}", on_click=_fill_validate, args=(resp, src, JSON_MODE))
        note("Examples fill in the form and run straight away. Without a source, the source "
             "check is skipped.")

    with right:
        if submitted or st.session_state.pop("val_pending", False):
            schema, err = resolve_schema(st.session_state["val_mode"], st.session_state.get("val_schema", ""))
            if err:
                note(f"That schema doesn't work: {err}", RED)
                return
            decision = make_engine(schema).validate(
                (st.session_state["val_response"] or "")[:MAX_RESPONSE_CHARS],
                source=(st.session_state["val_source"] or "").strip()[:MAX_SOURCE_CHARS] or None,
            )
            st.session_state["val_result"] = {"decision": decision, "free_text": schema is None}
        if st.session_state.get("val_result"):
            render_validation(st.session_state["val_result"])
        else:
            note("Pick an example or paste an answer, then press Check.")


# ---------------------------------------------------------------------------
# Tab: Retry demo (scripted)
# ---------------------------------------------------------------------------
@st.fragment
def reask_section() -> None:
    note("The model is scripted here, so nothing goes over the network. Every answer goes through "
         f"all the checks again. After {MAX_RETRIES} retries the answer is blocked.")
    with st.container(horizontal=True, gap="small"):
        fixed = st.button("Broken, then fixed", type="primary")
        broken = st.button("Always broken")
    script = [BAD_JSON, GOOD] if fixed else [BAD_JSON] * (MAX_RETRIES + 1) if broken else None
    if script:
        st.session_state["reask_result"] = execute_run(
            Invoice, FakeProvider(script), "Return the Acme Corp invoice as JSON.", None, {})
    if st.session_state.get("reask_result"):
        render_run(st.session_state["reask_result"])


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Agent output guardrails", page_icon=":material/shield:", layout="wide")
html_block(CSS)
html_block('<div class="g-title">Agent output guardrails</div>')
html_block(
    '<p class="g-lede">Checks a model\'s answer before anyone sees it: personal data, toxic '
    "language, claims the source doesn't back up, and the shape of JSON. Then the answer is "
    "allowed, redacted, retried or blocked.</p>"
)

_warm = warm_state()
_loading = st.empty()
if not _warm["ready"]:
    with _loading.container():
        html_block('<div class="g-loading">Loading the check models. This only happens on the '
                   "first visit and takes 10 to 40 seconds.</div>")
ENGINE, DISABLED = load_engine()
_client, _client_note = load_gemini_client()
_warm["ready"] = True
_loading.empty()

model_name = DEFAULT_GEMINI_MODELS[0] if _client is not None else "offline model"
html_block(
    '<div class="g-meta">' + meta_items(model_name, f"{len(ENGINE.config.enabled)} checks",
                                        f"up to {MAX_RETRIES} retries")
    + f' · <span class="i"><a href="{REPO_URL}" target="_blank" rel="noreferrer">source</a></span></div>'
)
for name, err in DISABLED.items():
    note(f"The {CHECK_NAMES[name].lower()} check is off because its model didn't load ({err}).", AMBER)

with st.expander("How it works"):
    st.graphviz_chart(PIPELINE_DOT)
    st.markdown(
        "1. **JSON shape.** In JSON mode the answer has to parse and match the schema. "
        "Free text skips this.\n"
        "2. **Three checks at the same time.** Personal data (emails, phone numbers, ID and card "
        "numbers), toxic language (a small classifier), and whether each claim is backed by the "
        "source (skipped when there's no source).\n"
        "3. **Policy.** If a check can't run, the answer is blocked. Toxic answers are blocked. "
        "A wrong shape or an unsupported claim is retried while retries are left, then blocked. "
        "Personal data is redacted. Anything else is allowed.\n"
        f"4. **Retry.** The model gets the reason, its last answer with personal data removed, "
        f"and the source, then tries again, up to {MAX_RETRIES} times. Toxic answers are never "
        "retried."
    )

tab_ask, tab_validate, tab_reask = st.tabs(["Ask a model", "Check a response", "Retry demo"])

with tab_ask:
    if _client is None:
        note(f"{_client_note}, so a canned offline model answers instead. Add GEMINI_API_KEY to "
             "Streamlit secrets or the environment to use Gemini.", AMBER)
    ask_section()

with tab_validate:
    validate_section()

with tab_reask:
    reask_section()
