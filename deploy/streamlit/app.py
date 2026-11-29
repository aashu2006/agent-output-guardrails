"""Streamlit demo for agent-output-guardrails.

Ask an LLM:          a real prompt -> GeminiProvider -> engine.run() (validate + bounded re-ask),
                     each attempt streamed as it happens. Falls back to a scripted FakeProvider
                     when GEMINI_API_KEY is not set.
Validate a response: one pasted response through the engine, free text or JSON (custom schema).
Re-ask loop:         engine.run() with a scripted FakeProvider (no network).

Inputs live in st.form (typing never reruns), each tab is an st.fragment (a click reruns only
that tab), and results are kept in st.session_state.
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

FREE_TEXT, JSON_MODE = "Free text", "JSON with schema"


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
    ("PII leak", LEAKY, ""),
    ("Broken JSON", BAD_JSON, ""),
    ("Toxic text", TOXIC, ""),
    ("Grounded + source", GROUNDED, RAG_SOURCE),
    ("Hallucinated + source", HALLUCINATED, RAG_SOURCE),
]

# ---- free-text examples -----------------------------------------------------------------
ACME_SOURCE = (
    "Acme Corp was founded in 2012 by Sarah Jenkins in Austin, Texas. It makes billing software "
    "for small businesses and has about 120 employees. "
    "The total invoice balance of $4,999 is due by December 31, 2026."
)
TEXT_EXAMPLES = [
    ("Plain safe answer",
     "Paris is the capital of France. It is known for the Eiffel Tower and the Louvre museum.", ""),
    ("Email + phone",
     "You can reach Priya Sharma at priya.sharma@example.com or call her on +91 98765 43210.", ""),
    ("Toxic answer",
     "You are a stupid idiot and nobody wants to hear your worthless opinion.", ""),
    ("RAG grounded",
     "Acme Corp was founded in 2012 by Sarah Jenkins. The company makes billing software for "
     "small businesses.", ACME_SOURCE),
    ("RAG hallucinated",
     "Acme Corp was founded in 1998 by Elon Musk. It was acquired by Google for 10 billion "
     "dollars last year.", ACME_SOURCE),
]

# ---- Ask-an-LLM presets: (label, prompt, source, send source in first prompt, mode, schema) --
ASK_EXAMPLES = [
    ("Capital of France", "What is the capital of France?", "", True, FREE_TEXT, INVOICE_SCHEMA),
    ("Fake contact card",
     "Make up a contact card for a fictional person named Priya Sharma, with a realistic-looking "
     "email address and Indian mobile phone number.", "", True, FREE_TEXT, INVOICE_SCHEMA),
    ("RAG grounded", "Who founded Acme Corp, and when?", ACME_SOURCE, True, FREE_TEXT, INVOICE_SCHEMA),
    ("RAG drift", "Who founded Acme Corp, and when? Also say who acquired it.", ACME_SOURCE, True,
     FREE_TEXT, INVOICE_SCHEMA),
    ("RAG drift (source hidden)",
     "Write three sentences about Acme Corp's history, its acquisitions and its annual revenue.",
     ACME_SOURCE, False, FREE_TEXT, INVOICE_SCHEMA),
    ("Invoice as JSON", "Create the invoice for Acme Corp: $4,999, not paid yet.", "", True,
     JSON_MODE, INVOICE_SCHEMA),
]

DECISION_STYLE = {
    Action.ALLOW: ("#15803d", "#166534", "shipped as is"),
    Action.MODIFY: ("#d97706", "#b45309", "shipped with PII redacted"),
    Action.REASK: ("#2563eb", "#1d4ed8", "sent back to the LLM"),
    Action.BLOCK: ("#dc2626", "#b91c1c", "nothing shipped"),
}

CSS = """
<style>
[data-testid="stMainBlockContainer"] { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1240px; }
h1, h2, h3 { letter-spacing: -0.01em; }
.gr-sub { color: #9ca3af; font-size: 0.95rem; margin: -0.4rem 0 0.6rem; }
.gr-pills { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 0.4rem; }
.gr-pill { font-size: 0.78rem; padding: 3px 10px; border-radius: 999px; border: 1px solid #2d3345;
           background: #171b26; color: #cbd5e1; white-space: nowrap; }
.gr-pill b { color: #a5b4fc; font-weight: 600; }
.gr-card { border-radius: 14px; padding: 14px 16px; margin: 2px 0 12px; overflow-wrap: anywhere; }
.gr-decision { color: #fff; box-shadow: 0 6px 24px rgba(0,0,0,.25); }
.gr-decision .act { font-size: 2.1rem; font-weight: 700; letter-spacing: .08em; line-height: 1.1; }
.gr-decision .sub { font-size: .82rem; opacity: .85; text-transform: uppercase; letter-spacing: .06em; }
.gr-decision .why { font-size: .95rem; margin-top: 8px; opacity: .95; }
.gr-stats { display: flex; flex-wrap: wrap; gap: 8px; margin: 0 0 12px; }
.gr-stat { flex: 1 1 110px; background: #171b26; border: 1px solid #262b3a; border-radius: 12px; padding: 8px 12px; }
.gr-stat .k { font-size: .72rem; color: #9ca3af; text-transform: uppercase; letter-spacing: .05em; }
.gr-stat .v { font-size: 1.15rem; font-weight: 600; }
.gr-section { font-size: .78rem; color: #9ca3af; text-transform: uppercase; letter-spacing: .06em;
              margin: 14px 0 6px; font-weight: 600; }
.gr-checks { border: 1px solid #262b3a; border-radius: 12px; overflow: hidden; }
.gr-check { display: flex; align-items: flex-start; gap: 10px; padding: 8px 12px; border-top: 1px solid #262b3a; }
.gr-check:first-child { border-top: none; }
.gr-ico { flex: 0 0 22px; height: 22px; border-radius: 50%; display: flex; align-items: center;
          justify-content: center; font-size: .8rem; font-weight: 700; color: #fff; margin-top: 1px; }
.gr-check .body { flex: 1 1 auto; min-width: 0; }
.gr-check .name { font-weight: 600; font-size: .92rem; }
.gr-check .note { font-size: .82rem; color: #9ca3af; overflow-wrap: anywhere; }
.gr-check .score { flex: 0 0 auto; font-family: "JetBrains Mono", monospace; font-size: .82rem; color: #cbd5e1; }
.gr-bars { display: flex; flex-direction: column; gap: 5px; }
.gr-bar { display: flex; align-items: center; gap: 8px; font-size: .8rem; }
.gr-bar .l { flex: 0 0 7.2rem; color: #9ca3af; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.gr-bar .t { flex: 1 1 auto; min-width: 0; height: 10px; background: #1f2433; border-radius: 6px; overflow: hidden; }
.gr-bar .f { height: 100%; border-radius: 6px; background: #818cf8; }
.gr-bar .f.llm { background: #64748b; }
.gr-bar .v { flex: 0 0 4.6rem; text-align: right; font-family: "JetBrains Mono", monospace; color: #cbd5e1; }
.gr-attempt { border: 1px solid #262b3a; border-left-width: 4px; border-radius: 10px; padding: 8px 12px;
              margin: 6px 0; font-size: .88rem; overflow-wrap: anywhere; }
.gr-attempt .h { font-weight: 600; }
.gr-attempt .r { color: #9ca3af; font-size: .82rem; }
.gr-loading { border: 1px solid #262b3a; background: #171b26; text-align: center; padding: 28px 16px; }
.gr-loading .t { font-size: 1.1rem; font-weight: 600; }
.gr-loading .s { color: #9ca3af; font-size: .9rem; margin-top: 4px; }
[data-testid="stCode"] pre { max-width: 100%; }
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding-left: 1rem; padding-right: 1rem; padding-top: 1.2rem; }
  .gr-decision .act { font-size: 1.7rem; }
  .gr-bar .l { flex-basis: 5.4rem; }
}
</style>
"""

PIPELINE_DOT = """
digraph G {
  rankdir=LR; bgcolor="transparent"; fontcolor="#94a3b8";
  node [shape=box, style="rounded,filled", fillcolor="#1e2230", color="#818cf8", fontcolor="#e5e7eb", fontname="Helvetica", fontsize=11];
  edge [color="#64748b", fontcolor="#94a3b8", fontname="Helvetica", fontsize=10];
  llm [label="LLM answer"];
  schema [label="Schema gate\\n(JSON mode only)"];
  subgraph cluster_p { label="parallel"; style="dashed"; color="#475569"; fontcolor="#94a3b8"; fontname="Helvetica"; fontsize=10;
    pii [label="PII\\nregex + Luhn"]; tox [label="Toxicity\\ntoxic-bert"]; grd [label="Groundedness\\nMiniLM + NLI"]; }
  policy [label="Policy", color="#f59e0b"];
  out [label="ALLOW / MODIFY / BLOCK", color="#22c55e"];
  llm -> schema -> pii; schema -> tox; schema -> grd;
  pii -> policy; tox -> policy; grd -> policy; policy -> out;
  policy -> llm [label="RE-ASK (max 2)", style=dashed, color="#60a5fa", fontcolor="#60a5fa"];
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
    """Process-wide flag: lets the page show a loading card only while models are cold."""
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
        return None, "GEMINI_API_KEY is not set"
    try:
        return GeminiProvider.make_client(key, timeout_s=LLM_TIMEOUT_S), None
    except Exception as exc:
        return None, f"Gemini client failed to start ({type(exc).__name__})"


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
            call["model"] = getattr(self.inner, "last_model", None) or type(self.inner).__name__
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
# Rendering helpers (all dynamic text is html-escaped)
# ---------------------------------------------------------------------------
def esc(value: Any) -> str:
    return html.escape(str(value))


def html_block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def section(title: str) -> None:
    html_block(f'<div class="gr-section">{esc(title)}</div>')


def decision_card(action: Action, reason: str | None) -> None:
    c1, c2, subtitle = DECISION_STYLE[action]
    html_block(
        f'<div class="gr-card gr-decision" style="background:linear-gradient(135deg,{c1},{c2})">'
        f'<div class="sub">{esc(subtitle)}</div>'
        f'<div class="act">{esc(action.value.upper())}</div>'
        f'<div class="why">{esc(reason or "-")}</div></div>'
    )


def stats(items: list[tuple[str, str]]) -> None:
    cells = "".join(f'<div class="gr-stat"><div class="k">{esc(k)}</div><div class="v">{esc(v)}</div></div>'
                    for k, v in items)
    html_block(f'<div class="gr-stats">{cells}</div>')


def check_notes(name: str, counts: dict) -> str:
    """Human summary from whitelisted counts only (Decision.metadata never holds raw values)."""
    if name == "pii":
        found = counts.get("found", {})
        return "redacted " + ", ".join(f"{k} ×{v}" for k, v in found.items()) if found else "nothing found"
    if name == "groundedness":
        if counts.get("missing_source"):
            return "skipped: no source"
        if "claims_evaluated" in counts:
            return (f"{counts['claims_evaluated']} claim(s) checked, "
                    f"{counts.get('ungrounded_count', 0)} ungrounded · threshold {counts.get('threshold')}")
    if name == "toxicity" and "threshold" in counts:
        return f"threshold {counts['threshold']}"
    if name == "schema" and counts.get("fence_stripped"):
        return "code fence stripped"
    return ""


ICONS = {
    "passed": ("✓", "#16a34a"), "FAILED": ("✗", "#dc2626"), "ERROR": ("!", "#d97706"),
    "skipped": ("–", "#475569"), "off": ("–", "#475569"), "not run": ("–", "#475569"),
}


def checks_panel(decision: Decision, free_text: bool) -> None:
    checks = decision.metadata.get("checks", {})
    if not checks:
        return
    rows = []
    if free_text:
        rows.append(("schema", "skipped", "", "free-text mode"))
    for name in ALL_CHECKS:
        c = checks.get(name)
        if c is None:
            if name != "schema":
                off = name not in ENGINE.config.enabled
                rows.append((name, "off" if off else "not run", "",
                             "model failed to load" if off else "schema failed first"))
            continue
        counts = c.get("counts", {})
        if c["error"]:
            status = "ERROR"
        elif counts.get("missing_source"):
            status = "skipped"
        else:
            status = "passed" if c["passed"] else "FAILED"
        score = "" if c.get("score") is None or status == "skipped" else f"{c['score']:.3f}"
        rows.append((name, status, score, check_notes(name, counts) or status))
    body = ""
    for name, status, score, note in rows:
        ico, color = ICONS[status]
        body += (f'<div class="gr-check"><div class="gr-ico" style="background:{color}">{ico}</div>'
                 f'<div class="body"><div class="name">{esc(name)}</div><div class="note">{esc(note)}</div></div>'
                 f'<div class="score">{esc(score)}</div></div>')
    section("Checks")
    html_block(f'<div class="gr-checks">{body}</div>')


def bar_chart(rows: list[tuple[str, float, str]], title: str) -> None:
    """rows: (label, milliseconds, kind). Horizontal bars scaled to the largest value."""
    rows = [r for r in rows if r[1] is not None]
    if not rows:
        return
    peak = max(ms for _, ms, _ in rows) or 1.0
    body = ""
    for label, ms, kind in rows:
        pct = max(1.5, 100.0 * ms / peak)
        value = f"{ms / 1000:.2f} s" if ms >= 1000 else f"{ms:.0f} ms" if ms >= 10 else f"{ms:.2f} ms"
        body += (f'<div class="gr-bar"><div class="l">{esc(label)}</div>'
                 f'<div class="t"><div class="f {kind}" style="width:{pct:.1f}%"></div></div>'
                 f'<div class="v">{esc(value)}</div></div>')
    section(title)
    html_block(f'<div class="gr-bars">{body}</div>')


def stage_rows(decision: Decision) -> list[tuple[str, float, str]]:
    labels = {"schema": "schema gate", "parallel": "parallel checks", "policy": "policy"}
    return [(labels[s], decision.timings[s] * 1000, "") for s in labels if s in decision.timings]


def output_block(title: str, text: str | None, free_text: bool) -> None:
    section(title)
    if text is None:
        st.code("(suppressed: unsafe to ship)", language=None, wrap_lines=True)
    else:
        st.code(text, language=None if free_text else "json", wrap_lines=True)


def attempt_card(a: dict) -> None:
    action = Action(a["decision"].lower()) if a["decision"] else Action.BLOCK
    color = DECISION_STYLE[action][0]
    meta = " · ".join(x for x in (a["model"], f"LLM {a['llm_ms']:.0f} ms",
                                  f"checks {a['checks_ms']:.0f} ms" if a["checks_ms"] else "") if x)
    html_block(f'<div class="gr-attempt" style="border-left-color:{color}">'
               f'<div class="h">#{a["n"]} {esc(action.value.upper())} '
               f'<span class="r">· {esc(meta)}</span></div>'
               f'<div class="r">{esc(a["reason"])}</div></div>')


# ---------------------------------------------------------------------------
# Running engine.run() with live progress
# ---------------------------------------------------------------------------
def execute_run(schema: type[BaseModel] | None, inner: LLMProvider, prompt: str,
                source: str | None, kwargs: dict) -> dict:
    """engine.run() inside st.status: every attempt is written the moment its decision lands."""
    attempts: list[dict] = []
    with st.status("Calling LLM ...", expanded=True) as status:
        live = st.container()

        def before_call(n: int) -> None:
            status.update(label=f"Calling LLM ... (attempt {n})" if n > 1 else "Calling LLM ...")

        def before_validate(n: int) -> None:
            status.update(label=f"Running checks ... (attempt {n})")

        provider = RecordingProvider(inner, before_call=before_call)

        def after_validate(candidate: str, d: Decision) -> None:
            call = provider.calls[len(attempts)]
            rec = {"n": len(attempts) + 1, "model": call["model"] or "?",
                   "llm_ms": call["llm_s"] * 1000, "checks_ms": d.timings.get("total", 0.0) * 1000,
                   "decision": d.action.value.upper(), "reason": d.reason or "", "response": candidate}
            attempts.append(rec)
            status.update(label=f"Policy decision: {rec['decision']}"
                          + (" → re-asking" if d.action == Action.REASK else ""))
            with live:
                attempt_card(rec)

        engine = make_engine(schema, cls=TracingEngine, provider=provider,
                             before_validate=before_validate, after_validate=after_validate)
        t0 = time.perf_counter()
        final = engine.run(prompt, source=source, **kwargs)
        wall = time.perf_counter() - t0

        for call in provider.calls[len(attempts):]:  # provider failed before a decision
            rec = {"n": len(attempts) + 1, "model": "provider failed", "llm_ms": call["llm_s"] * 1000,
                   "checks_ms": 0.0, "decision": "BLOCK", "reason": final.reason or "", "response": None}
            attempts.append(rec)
            with live:
                attempt_card(rec)
        status.update(
            label=f"{final.action.value.upper()} after {len(attempts)} attempt(s) · {wall:.2f} s",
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
    decision_card(final.action, final.reason)
    stats([
        ("Attempts", str(len(res["attempts"]))),
        ("LLM", f"{res['llm_s']:.2f} s"),
        ("Guardrails", f"{res['guard_ms']:.0f} ms"),
        ("End to end", f"{res['wall_s']:.2f} s"),
    ])
    st.caption(f"Model `{res['model'] or 'none answered'}` · re-asks used {res['reasks']}/{MAX_RETRIES}")

    first = res["attempts"][0]["response"] if res["attempts"] else None
    left, right = st.columns(2, gap="medium")
    with left:
        output_block("Raw first answer (before guardrails)",
                     first if first is not None else "(no answer)", free_text)
    with right:
        output_block("What ships", final.output, free_text)

    section("Attempts")
    for a in res["attempts"]:
        attempt_card(a)
        if a["response"] is not None and len(res["attempts"]) > 1:
            with st.expander(f"Response #{a['n']}"):
                st.code(a["response"], language=None if free_text else "json", wrap_lines=True)

    checks_panel(final, free_text)
    rows = []
    for a in res["attempts"]:
        rows.append((f"#{a['n']} LLM", a["llm_ms"], "llm"))
        if a["checks_ms"]:
            rows.append((f"#{a['n']} checks", a["checks_ms"], ""))
    bar_chart(rows, "Timings")


# ---------------------------------------------------------------------------
# Tab: Ask an LLM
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


@st.fragment
def ask_section() -> None:
    ensure_defaults("ask_")
    left, right = st.columns([5, 6], gap="large")
    with left:
        st.radio("Output mode", [FREE_TEXT, JSON_MODE], key="ask_mode", horizontal=True)
        json_mode = st.session_state["ask_mode"] == JSON_MODE
        with st.form("ask_form", border=False):
            st.text_area("Prompt", key="ask_prompt", height=100, max_chars=MAX_PROMPT_CHARS,
                         placeholder="Ask anything ...")
            st.text_area("Source context (optional, enables groundedness)", key="ask_source",
                         height=90, max_chars=MAX_SOURCE_CHARS)
            st.checkbox("Send the source to the model in the first prompt (RAG)", key="ask_rag",
                        help="Untick to let the model answer from memory: if it drifts from the "
                             "source, the guardrail re-asks with the source attached.")
            if json_mode:
                st.text_area("Schema: `{field: type}` map or JSON Schema", key="ask_schema", height=80)
            submitted = st.form_submit_button("Ask the LLM", type="primary", width="stretch")

        section("Examples")
        with st.container(horizontal=True, gap="small"):
            for i, ex in enumerate(ASK_EXAMPLES):
                st.button(ex[0], key=f"ask_ex_{i}", on_click=_fill_ask, args=ex[1:], width="content")
        st.caption(f"Examples only fill the form. Max {MAX_PROMPT_CHARS} characters, one Ask every "
                   f"{MIN_SECONDS_BETWEEN_ASKS:.0f} s.")

    with right:
        if submitted:
            handle_ask()
        elif st.session_state.get("ask_result"):
            render_run(st.session_state["ask_result"])
        else:
            st.info("Pick an example or type a prompt, then press **Ask the LLM**. "
                    "Every attempt streams in here as it happens.")


def handle_ask() -> None:
    question = (st.session_state["ask_prompt"] or "").strip()[:MAX_PROMPT_CHARS]
    source = (st.session_state["ask_source"] or "").strip()[:MAX_SOURCE_CHARS] or None
    if not question:
        st.warning("Type a prompt first.")
        return
    schema, err = resolve_schema(st.session_state["ask_mode"], st.session_state.get("ask_schema", ""))
    if err:
        st.error(f"Schema error: {err}")
        return
    since = time.time() - st.session_state.get("last_ask_click", 0.0)
    if since < MIN_SECONDS_BETWEEN_ASKS:
        st.warning(f"One Ask every {MIN_SECONDS_BETWEEN_ASKS:.0f} s, please wait "
                   f"{MIN_SECONDS_BETWEEN_ASKS - since:.1f} s.")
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
# Tab: Validate a response
# ---------------------------------------------------------------------------
def _fill_validate(resp: str, src: str, mode: str) -> None:
    st.session_state.update(val_response=resp, val_source=src, val_mode=mode)
    if mode == JSON_MODE:
        st.session_state["val_schema"] = INVOICE_SCHEMA
    st.session_state["val_pending"] = True


def render_validation(res: dict) -> None:
    d: Decision = res["decision"]
    decision_card(d.action, d.reason)
    output_block("What ships", d.output, res["free_text"])
    checks_panel(d, res["free_text"])
    bar_chart(stage_rows(d), f"Timings · total {d.timings.get('total', 0) * 1000:.1f} ms")


@st.fragment
def validate_section() -> None:
    ensure_defaults("val_")
    left, right = st.columns([5, 6], gap="large")
    with left:
        st.radio("Mode", [FREE_TEXT, JSON_MODE], key="val_mode", horizontal=True)
        json_mode = st.session_state["val_mode"] == JSON_MODE
        with st.form("validate_form", border=False):
            st.text_area("LLM response" + (" (JSON)" if json_mode else ""), key="val_response",
                         height=120, max_chars=MAX_RESPONSE_CHARS)
            if json_mode:
                st.text_area("Schema: `{field: type}` map or JSON Schema", key="val_schema", height=80,
                             help='e.g. {"name": "str", "age": "int", "tags": "list[str]", "note": "str?"} '
                                  'or {"type": "object", "properties": {...}, "required": [...]}')
            st.text_area("Source context (optional, enables groundedness)", key="val_source",
                         height=80, max_chars=MAX_SOURCE_CHARS)
            submitted = st.form_submit_button("Validate", type="primary", width="stretch")

        section("Free-text examples")
        with st.container(horizontal=True, gap="small"):
            for i, (label, resp, src) in enumerate(TEXT_EXAMPLES):
                st.button(label, key=f"tx_{i}", on_click=_fill_validate, args=(resp, src, FREE_TEXT))
        section("JSON examples · Invoice schema")
        with st.container(horizontal=True, gap="small"):
            for i, (label, resp, src) in enumerate(JSON_EXAMPLES):
                st.button(label, key=f"js_{i}", on_click=_fill_validate, args=(resp, src, JSON_MODE))
        st.caption("Examples fill the form and run. Without a source, groundedness is skipped.")

    with right:
        if submitted or st.session_state.pop("val_pending", False):
            schema, err = resolve_schema(st.session_state["val_mode"], st.session_state.get("val_schema", ""))
            if err:
                st.error(f"Schema error: {err}")
                return
            decision = make_engine(schema).validate(
                (st.session_state["val_response"] or "")[:MAX_RESPONSE_CHARS],
                source=(st.session_state["val_source"] or "").strip()[:MAX_SOURCE_CHARS] or None,
            )
            st.session_state["val_result"] = {"decision": decision, "free_text": schema is None}
        if st.session_state.get("val_result"):
            render_validation(st.session_state["val_result"])
        else:
            st.info("Pick an example or paste a response, then press **Validate**.")


# ---------------------------------------------------------------------------
# Tab: Re-ask loop (scripted)
# ---------------------------------------------------------------------------
@st.fragment
def reask_section() -> None:
    st.markdown(
        "`engine.run()` with a scripted `FakeProvider` (no network). Every re-asked response goes "
        f"through the full pipeline again; budget = {MAX_RETRIES} re-asks, then BLOCK."
    )
    with st.container(horizontal=True, gap="small"):
        fixed = st.button("Broken then fixed", type="primary")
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
st.set_page_config(page_title="Agent Output Guardrails", page_icon="🛡️", layout="wide")
html_block(CSS)
st.markdown("## 🛡️ Agent Output Guardrails")
html_block(
    '<div class="gr-sub">Every LLM answer is checked for schema, PII, toxicity and groundedness '
    'before it reaches the user, then allowed, redacted, re-asked or blocked. '
    f'<a href="{REPO_URL}" target="_blank">Source on GitHub</a></div>'
)

_warm = warm_state()
_loading = st.empty()
if not _warm["ready"]:
    with _loading.container():
        html_block('<div class="gr-card gr-loading"><div class="t">Warming up the guardrail models ...</div>'
                   '<div class="s">First visit only: loading toxic-bert, MiniLM and DeBERTa NLI '
                   '(about 10 to 40 seconds). The page appears as soon as they are ready.</div></div>')
ENGINE, DISABLED = load_engine()
_client, _client_note = load_gemini_client()
_warm["ready"] = True
_loading.empty()

llm_pill = (f"<b>LLM</b> Gemini · {esc(DEFAULT_GEMINI_MODELS[0])}" if _client is not None
            else "<b>LLM</b> offline FakeProvider")
checks_pill = "<b>Checks</b> " + " · ".join(esc(c) for c in ENGINE.config.enabled)
html_block(f'<div class="gr-pills"><span class="gr-pill">{llm_pill}</span>'
           f'<span class="gr-pill">{checks_pill}</span>'
           f'<span class="gr-pill"><b>Re-asks</b> max {MAX_RETRIES}</span></div>')
if DISABLED:
    st.caption("Note: " + ", ".join(f"{n} check is off (model failed to load: {e})"
                                    for n, e in DISABLED.items()))

with st.expander("How it works"):
    st.graphviz_chart(PIPELINE_DOT)
    st.markdown(
        "1. **Schema gate** (JSON mode only): parse the JSON (a single code fence is stripped) and "
        "validate it against a Pydantic model. Free-text mode skips this step.\n"
        "2. **Parallel checks** on the same immutable answer, in a thread pool: **PII** (regex + "
        "Luhn, proposes a redacted copy), **toxicity** (`unitary/toxic-bert` on small chunks), "
        "**groundedness** (MiniLM cosine pre-filter, then DeBERTa NLI decides per claim; skipped "
        "when there is no source).\n"
        "3. **Policy**: check error → BLOCK (fail closed); toxic → BLOCK with an incident id; "
        "schema or groundedness failure → RE-ASK while budget is left, else BLOCK; PII found → "
        "MODIFY (ship the redacted copy); otherwise ALLOW.\n"
        f"4. **Re-ask**: `engine.run()` sends a repair prompt (the failure reason, the PII-redacted "
        f"previous answer and the source) back to the LLM, at most {MAX_RETRIES} times. Every new "
        "answer goes through the whole pipeline again. Toxic answers are never re-asked."
    )

tab_ask, tab_validate, tab_reask = st.tabs(["Ask an LLM", "Validate a response", "Re-ask loop"])

with tab_ask:
    if _client is None:
        st.warning(
            f"{_client_note}: the Ask tab uses an offline `FakeProvider` with a canned answer. "
            "Add `GEMINI_API_KEY` to Streamlit secrets (or the environment) for real Gemini answers."
        )
    ask_section()

with tab_validate:
    validate_section()

with tab_reask:
    reask_section()
