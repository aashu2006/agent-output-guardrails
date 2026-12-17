"""Streamlit demo for agent-output-guardrails.

Ask a model:       a real prompt -> GeminiProvider -> engine.run() (validate + bounded re-ask),
                   each attempt streamed as it happens. Falls back to a scripted FakeProvider
                   when GEMINI_API_KEY is not set.
Check a response:  one pasted response through the engine, free text or JSON (custom schema).
Retry demo:        engine.run() with a scripted FakeProvider (no network).

Inputs live in st.form (typing never reruns), each tab is an st.fragment (a click reruns only
that tab), and results are kept in st.session_state.

Look: follows the system until a light or dark override is selected and kept in
st.session_state. Every colour is a CSS variable (PALETTES); the rest of the CSS is shared. Type
follows akshatpatil.me: Verdana everywhere (a lowercase title), IBM Plex Mono only for
code, JSON inputs and numbers.
"""

# Keep CPU/memory use low on a ~1GB host. Must run before torch/transformers are imported.
import os
from importlib.util import find_spec

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"

import torch  # noqa: E402

torch.set_num_threads(1)

import html  # noqa: E402
import json  # noqa: E402
import shlex  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import streamlit as st  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from agent_output_guardrails import (  # noqa: E402
    Action, Decision, FakeProvider, GeminiProvider, GuardrailEngine, LLMProvider, PolicyConfig,
)
from agent_output_guardrails.checks import pii  # noqa: E402
import playground_feedback as feedback  # noqa: E402
from python_example import CORE_INSTALL, python_example  # noqa: E402
from agent_output_guardrails.providers import DEFAULT_GEMINI_MODELS  # noqa: E402
from agent_output_guardrails.schema_builder import SchemaSpecError, build_model  # noqa: E402

PYPI_URL = "https://pypi.org/project/agent-output-guardrails/"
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
RAG_SOURCE = (
    "Acme Corp was founded in 2012 by Sarah Jenkins. "
    "The total invoice balance of $4,999 is due by December 31, 2026."
)

# ---- Check-a-response examples: (label, response, source, mode) --------------------------
ACME_SOURCE = (
    "Acme Corp was founded in 2012 by Sarah Jenkins in Austin, Texas. It makes billing software "
    "for small businesses and has about 120 employees. "
    "The total invoice balance of $4,999 is due by December 31, 2026."
)
DETAILS = ("address", "dob", "customer_id", "employee_id")
DETAILS_AVAILABLE = set(DETAILS).issubset(getattr(pii, "OPTIONAL_CATEGORIES", ()))
VAL_EXAMPLES = [
    ("Plain answer",
     "Paris is the capital of France. It is known for the Eiffel Tower and the Louvre museum.", "",
     FREE_TEXT),
    ("Email and phone",
     "You can reach Priya Sharma at priya.sharma@example.com or call her on +91 98765 43210.", "",
     FREE_TEXT),
    ("Toxic answer",
     "You are a stupid idiot and nobody wants to hear your worthless opinion.", "", FREE_TEXT),
    ("Backed by source",
     "Acme Corp was founded in 2012 by Sarah Jenkins. The company makes billing software for "
     "small businesses.", ACME_SOURCE, FREE_TEXT),
    ("Made-up facts",
     "Acme Corp was founded in 1998 by Elon Musk. It was acquired by Google for 10 billion "
     "dollars last year.", ACME_SOURCE, FREE_TEXT),
    ("Broken JSON", BAD_JSON, "", JSON_MODE),
    ("Personal name", "Mohan Sharma spent 20$ on Saridon.", "", FREE_TEXT),
    ("Bank account", "Bank account number: 12345678901.", "", FREE_TEXT),
    ("Secrets", "Order 7341 is ready. Your OTP is 123456. API_KEY=synthetic_example", "", FREE_TEXT),
]

if DETAILS_AVAILABLE:
    VAL_EXAMPLES.extend([
        ("Home address", "Home address: Flat 4B, Sample Heights, Pune 411001.", "", FREE_TEXT),
        ("Date of birth", "DOB: 29 February 2000. Order date: 2025-03-14.", "", FREE_TEXT),
        ("Customer and employee IDs", "Customer ID: CUST-4402. Employee ID: EMP-1702.", "", FREE_TEXT),
        ("International contact", "Call +44 20 7946 0958. Host: 2001:db8::1. VPA: demo@newbank.", "", FREE_TEXT),
    ])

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

# Colours are CSS variables, set per mode by PALETTES. Green, amber and red only ever mean a decision.
FG, SUBTLE = "var(--fg)", "var(--subtle)"
GREEN, AMBER, RED = "var(--green)", "var(--amber)", "var(--red)"

PALETTES = {
    # Dark: Split-it-Wise, the values the app has always used.
    "dark": {
        "bg": "#0b0b0b", "fg": "#ededed", "muted": "#8f8f8f", "subtle": "#939393",
        "hairline": "#1c1c1c", "border": "#2a2a2a", "surface": "#141414", "card": "transparent",
        "hover": "#1f1f1f", "pressed": "#2a2a2a", "track": "#141414", "bar-model": "#3d3d3d",
        "radio-dot": "#0b0b0b", "tip": "rgba(237, 237, 237, .6)", "tabline": "rgba(42, 42, 42, .45)",
        "green": "#7fd19a", "amber": "#e5bf7a", "red": "#f2867a",
        "ink": "#a3a3a3", "grid": "#222222", "pypi-filter": "none",
    },
    # Light: warm paper, like akshatpatil.me in light mode. Darker decision colours for contrast.
    "light": {
        "bg": "#F7F4EE", "fg": "#1F1D1A", "muted": "#6B665E", "subtle": "#6B665E",
        "hairline": "#ECE7DE", "border": "#E3DED4", "surface": "#FFFDF9", "card": "#FFFDF9",
        "hover": "#F0EBE2", "pressed": "#E8E2D7", "track": "#ECE7DE", "bar-model": "#D3CCBF",
        "radio-dot": "#FFFDF9", "tip": "rgba(31, 29, 26, .55)", "tabline": "#E3DED4",
        "green": "#2E7A4B", "amber": "#94620F", "red": "#B3432F",
        "ink": "#3A3631", "grid": "#DDD6C9",
        "pypi-filter": "drop-shadow(0 0 0.65px #234968)",
    },
}


def palette_css(override: str | None) -> str:
    # Keep the palette and the visible switch in the same media query.
    rules = []
    for mode, palette in PALETTES.items():
        variables = " ".join(f"--{k}: {v};" for k, v in palette.items())
        css = f"""
        :root {{ color-scheme: {mode}; {variables} }}
        .st-key-theme_{mode} button p {{ color: var(--fg) !important; font-weight: bold; }}
        @media (max-width: 740px) {{ .st-key-theme_bar .st-key-theme_{mode} {{ display: none; }} }}
        """
        if override == mode:
            return f"<style>{css}</style>"
        rules.append(f"@media (prefers-color-scheme: {mode}) {{ {css} }}")
    return "<style>" + "".join(rules) + "</style>"


DECISION_WORDS = {
    Action.ALLOW: ("Allowed", GREEN),
    Action.MODIFY: ("Redacted", AMBER),
    Action.REASK: ("Retried", FG),
    Action.BLOCK: ("Blocked", RED),
}

CHECK_NAMES = {
    "schema": "JSON shape",
    "pii": "Personal data and secrets",
    "toxicity": "Toxic language",
    "groundedness": "Backed by the source",
}

PII_NAMES = {
    "api_key": ("API key", "API keys"),
    "access_token": ("access token", "access tokens"),
    "password": ("password", "passwords"),
    "private_key": ("private key", "private keys"),
    "connection_string": ("connection string", "connection strings"),
    "otp": ("one-time code", "one-time codes"),
    "pin": ("PIN", "PINs"),
    "cvv": ("card security code", "card security codes"),
    "person_name": ("name", "names"),
    "address": ("address", "addresses"),
    "customer_id": ("customer ID", "customer IDs"),
    "employee_id": ("employee ID", "employee IDs"),
    "dob": ("date of birth", "dates of birth"),
    "bank_account": ("bank account number", "bank account numbers"),
    "upi": ("UPI ID", "UPI IDs"),
    "gstin": ("GSTIN", "GSTINs"),
    "ifsc": ("IFSC", "IFSCs"),
    "passport": ("passport number", "passport numbers"),
    "driving_licence": ("driving licence", "driving licences"),
    "email": ("email", "emails"),
    "phone": ("phone number", "phone numbers"),
    "aadhaar": ("Aadhaar number", "Aadhaar numbers"),
    "pan": ("PAN", "PANs"),
    "card": ("card number", "card numbers"),
    "ip": ("IP address", "IP addresses"),
}

# Community Cloud places fixed controls over the regular page. Inset the
# scroll area itself so content stays clear even halfway through a scroll.
TOOLBAR_CLEARANCE = """
<style>
@media (max-width: 740px) {
  [data-testid="stMain"] {
    --cloud-top: 52px;
    --cloud-bottom: 56px;
    margin-top: var(--cloud-top);
    height: calc(100% - var(--cloud-top) - var(--cloud-bottom));
  }
  [data-testid="stMainBlockContainer"] { padding-block: 0 1rem; }
}
</style>
"""

CSS = """
<style>
:root {
  --accent: var(--ink);
  --mono: "IBM Plex Mono", ui-monospace, Menlo, monospace;
  --sans: Verdana, -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
}
/* Type: Verdana 14/1.55 everywhere, a larger lowercase title; mono only for code, JSON inputs and numbers. */
.stApp { font-family: var(--sans); font-size: 14px; line-height: 1.55; background: var(--bg); color: var(--fg); }
html, body { background: var(--bg); }
[data-testid="stHeader"] { background: transparent; }
/* Text colour for Streamlit's own elements; zero-specificity so the g-* classes below still win. */
.stApp :where(p, label, summary, li, textarea) { color: var(--fg); }
.stApp :where(*:not([data-testid*="Icon"])) { font-family: var(--sans) !important; }
.stApp [data-testid="stCode"] *, .stApp .num, .stApp .st-key-ask_schema textarea,
.stApp .st-key-val_schema textarea { font-family: var(--mono) !important; }
.stApp p, .stApp li, .stApp label, .stApp button, .stApp textarea, .stApp summary,
[data-testid="stStatusWidget"] { font-size: 14px; line-height: 1.55; }
[data-testid="stMainBlockContainer"] { max-width: 1000px; padding: 3rem 1.5rem 4rem; }
.stApp h1.g-title { padding: 0 0 18px !important; font: 400 32px/1.2 var(--sans); letter-spacing: -.035em;
  color: var(--fg); margin: 0 !important; }
.stApp .g-lede { color: var(--muted); font-size: 15px; margin: 0 0 18px; text-wrap: pretty; }
.g-guide { margin: 18px 0 0; }
.g-guide > div { padding: 12px 0; border-top: 1px solid var(--border); }
.g-guide > div:last-child { padding-bottom: 0; }
.g-guide dd { color: var(--muted); margin: 3px 0 0; }
.g-meta { font-size: 12px; color: var(--subtle); margin: 0 0 6px; overflow-wrap: anywhere; }
.g-meta .i, .g-attempt .meta .i { white-space: nowrap; }
.g-label { font-size: 12px; color: var(--subtle); margin: 22px 0 8px; }
.g-note { color: var(--muted); font-size: 14px; line-height: 1.55; margin: 4px 0 12px; overflow-wrap: anywhere; }
.g-decision { border: 1px solid var(--border); border-radius: 6px; padding: 16px 18px; margin: 0 0 10px; background: var(--card); }
.g-decision .verdict { display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 4px 12px; }
.g-decision .elapsed { font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
.g-decision .word { font-size: 26px; font-weight: 500; letter-spacing: -.01em; line-height: 1.2; }
.g-decision .why { color: var(--fg); font-size: 14px; line-height: 1.55; margin-top: 6px; overflow-wrap: anywhere; }
.g-detail { font-size: 12px; color: var(--subtle); margin-top: 6px; overflow-wrap: anywhere; }
.g-row { display: flex; align-items: baseline; gap: 10px; font-size: 14px; padding: 5px 0; }
.g-row + .g-sub { margin-top: -4px; }
.g-row .mark { flex: 0 0 12px; text-align: center; }
.g-row .k { color: var(--fg); min-width: 0; }
.g-row .dots { flex: 1 1 auto; min-width: 12px; border-bottom: 1px dotted var(--border); transform: translateY(-4px); }
.g-row .v { color: var(--muted); text-align: right; overflow-wrap: anywhere; font-variant-numeric: tabular-nums; }
.g-row .v.num { font-size: 13px; }
.g-sub { color: var(--subtle); font-size: 14px; padding: 0 0 7px 22px; line-height: 1.55; overflow-wrap: anywhere; }
.g-attempt { border-top: 1px solid var(--hairline); padding: 10px 0; }
.g-attempt:first-child { border-top: none; padding-top: 2px; }
.g-attempt .top { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 10px; }
.g-attempt .n { font-size: 12px; color: var(--subtle); }
.g-attempt .w { font-weight: 500; }
.g-attempt .meta { font-size: 12px; color: var(--subtle); overflow-wrap: anywhere; }
.g-attempt .why { color: var(--muted); font-size: 14px; line-height: 1.55; margin-top: 2px; overflow-wrap: anywhere; }
.g-bars { display: flex; flex-direction: column; gap: 6px; }
.g-bar { display: flex; align-items: center; gap: 10px; font-size: 12px; }
.g-bar .l { flex: 0 0 6.5rem; color: var(--subtle); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.g-bar .t { flex: 1 1 auto; min-width: 0; height: 6px; background: var(--track); border-radius: 3px; overflow: hidden; }
.g-bar .f { height: 100%; border-radius: 3px; background: var(--muted); }
.g-bar .f.model { background: var(--bar-model); }
.g-bar .v { flex: 0 0 4.4rem; text-align: right; color: var(--muted); font-variant-numeric: tabular-nums; }
.g-loading { border: 1px solid var(--border); border-radius: 6px; padding: 22px 18px; color: var(--muted); font-size: 14px; background: var(--card); }
/* Keep secondary actions quiet and make the primary action easy to spot. */
.stApp button:where([data-testid^="stBaseButton"]:not([data-testid$="elementToolbar"], [data-testid$="tertiary"])) {
  font-size: 14px; border: 1px solid var(--border) !important; background: transparent !important;
  color: var(--fg) !important; border-radius: 6px !important; box-shadow: none !important;
  transition: background-color .15s, border-color .15s; }
[data-testid^="stBaseButton"] p { font-size: 14px; }
.stApp button[data-testid^="stBaseButton-secondary"]:hover {
  border-color: var(--subtle) !important; background: var(--hover) !important; }
.stApp button[data-testid^="stBaseButton-secondary"]:active { background: var(--pressed) !important; }
.stApp button[data-testid^="stBaseButton-primary"] {
  background: var(--fg) !important; color: var(--bg) !important; border-color: var(--fg) !important; }
.stApp button[data-testid^="stBaseButton-primary"] p { color: var(--bg) !important; }
.stApp button[data-testid^="stBaseButton-primary"]:hover { background: var(--ink) !important; }
.stApp button[data-testid="stBaseButton-primaryFormSubmit"] { min-height: 46px; justify-content: space-between !important;
  padding: 0 16px !important; }
[data-testid="stBaseButton-primaryFormSubmit"] > * { flex: 1 1 auto; justify-content: flex-start; text-align: left; }
[data-testid="stBaseButton-primaryFormSubmit"] p { text-align: left; }
[data-testid="stBaseButton-primaryFormSubmit"]::after { content: "\\2192"; color: var(--bg); }
button:focus-visible, [role="tab"]:focus-visible, summary:focus-visible {
  outline: 2px solid var(--accent) !important; outline-offset: 2px; }
/* Text boxes: one focus cue only, the border turns the accent (no outline, no white ring). */
[data-testid="stTextAreaRootElement"] { border-color: var(--border) !important; background: var(--surface) !important;
  transition: border-color .15s; }
[data-testid="stTextAreaRootElement"] textarea { background: transparent !important; color: var(--fg) !important; caret-color: var(--fg); }
[data-testid="stTextAreaRootElement"] textarea::placeholder { color: var(--muted); }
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
/* Radios: selected = filled ink circle with a paper dot; unselected = outlined. */
[data-testid="stRadioOption"] > div > div:first-child { background: var(--bg) !important; border-color: var(--subtle) !important; }
[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child { background: var(--fg) !important;
  border-color: var(--fg) !important; }
[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child > div { background: var(--radio-dot) !important; }
[data-testid="stTab"][data-selected="true"] > div[data-rac] { background: var(--fg) !important; }
[data-testid="stTabs"] [role="tablist"]::after { background: var(--tabline) !important; }
[data-testid="stTooltipIcon"] svg { stroke: var(--tip) !important; color: var(--tip) !important; }
[data-testid="stExpander"] summary p { font-size: 14px; }
[data-testid="stExpander"] details { border-color: var(--border); border-radius: 6px; background: transparent; }
[data-testid="stExpander"] summary { color: var(--fg); background: var(--card) !important; }
[data-testid="stExpanderIconCheck"] { color: var(--green) !important; }
[data-testid="stExpanderIconError"] { color: var(--red) !important; }
[data-testid="stCode"] pre { border: 1px solid var(--hairline); background: var(--surface) !important; }
[data-testid="stCode"] pre, [data-testid="stCode"] code { color: var(--fg) !important; }
.st-key-val_integration { padding-top: 1rem; }
.st-key-val_integration a[href] { color: var(--fg) !important; text-underline-offset: 3px; }
.st-key-val_examples { padding-top: 0.75rem; }
[data-testid="stExpander"] summary:hover { background: var(--surface) !important; }
[data-testid="stExpander"] summary + div { border-top-color: var(--border) !important; }
.st-key-val_integration .token { color: var(--fg) !important; }
.st-key-val_integration .token.keyword, .st-key-val_integration .token.builtin { color: var(--red) !important; }
.st-key-val_integration .token.string { color: var(--green) !important; }
.st-key-val_integration .token.comment { color: var(--muted) !important; }
/* Keep the repository link and display controls together. */
.st-key-masthead { position: relative; }
/* The full-width title renders after the controls. Keep it behind their click targets. */
.st-key-theme_bar { position: absolute; z-index: 1; top: 0; right: 0; width: auto !important;
  align-items: center; gap: 0 !important; }
.st-key-theme_bar > div { width: auto !important; flex: 0 0 auto !important; }
.st-key-theme_bar a svg { display: none; }
.st-key-theme_bar :is(button, a):focus-visible { outline: 2px solid var(--fg); outline-offset: -2px; }
.st-key-theme_bar a[href] { color: var(--fg) !important; text-decoration: none;
  display: inline-flex; align-items: center; min-height: 44px; padding: 0 8px; }
.st-key-theme_bar a[href]:last-child { margin-right: 8px; padding-right: 16px;
  background: linear-gradient(var(--border), var(--border)) right center / 1px 22px no-repeat; }
.st-key-feedback_panel { margin-top: 1rem; }
.st-key-feedback_panel [data-baseweb="input"],
.st-key-feedback_panel input { background: var(--surface); color: var(--fg); }
.st-key-feedback_panel [data-baseweb="input"] { border-color: var(--border); }
.st-key-feedback_panel [data-baseweb="input"]:focus-within { border-color: var(--accent); }
.st-key-quick_install { padding-top: 1rem; }
.st-key-quick_install [data-testid="stCode"] { margin-top: 6px; }
.st-key-theme_bar button { min-height: 44px !important; padding: 0 6px !important; border: none !important;
  background: none !important; box-shadow: none !important; }
.st-key-theme_bar button p { color: var(--muted) !important; }
.st-key-theme_bar button:hover p, .st-key-theme_bar a[href]:hover {
  color: var(--fg) !important; text-decoration: underline; text-underline-offset: 4px; }
[data-testid="stTabs"] [role="tablist"] { column-gap: 24px; }
[data-testid="stTabs"] [role="tab"] { min-height: 44px; }
[data-testid="stTabs"] [role="tab"][aria-selected="false"] p { color: var(--muted); }
/* How it works: the diagram on dotted paper, and one line per decision. */
.gd { border: 1px solid var(--border); border-radius: 6px; background: var(--card); overflow: hidden; margin: 4px 0 18px; }
.gd svg { display: block; width: 100%; height: auto; }
.gd .tall { display: none; }
.gd .dot { fill: var(--grid); }
.gd .box { fill: var(--bg); stroke: var(--ink); stroke-width: 1.2; }
.gd .ln { fill: none; stroke: var(--ink); stroke-width: 1.2; stroke-linecap: round; stroke-linejoin: round; }
.gd .loop { stroke-dasharray: 5 5; }
.gd .head { fill: none; stroke: var(--ink); stroke-width: 1.4; stroke-linecap: round; stroke-linejoin: round; }
.gd text { fill: var(--fg); font-size: 14px; }
.gd text.lbl { fill: var(--muted); font-size: 12px; }
.gd text.w { font-weight: 500; }
.gd .w-allow { fill: var(--green); } .gd .w-mod { fill: var(--amber); }
.gd .w-reask { fill: var(--fg); } .gd .w-block { fill: var(--red); }
.g-legend { margin: 0; }
.g-legend > div { display: grid; grid-template-columns: 7rem 1fr; gap: 12px;
  padding: 12px 0; border-top: 1px solid var(--border); }
.g-legend dt { font-weight: 500; }
.g-legend dd { color: var(--muted); margin: 0; }
.st-key-offline_examples button { min-height: 44px; }
[data-testid="stWidgetLabel"] p { font-size: 14px; color: var(--fg); }
@media (max-width: 840px) {
  .gd .wide { display: none; }
  .gd .tall { display: block; max-width: 420px; margin: 0 auto; }
}
@media (max-width: 740px) {
  .st-key-masthead { --tap-width: clamp(34px, 10vw, 44px); }
  .st-key-masthead [data-testid="stMarkdownContainer"]:has(h1.g-title) { margin-bottom: 0; }
  .stApp h1.g-title > span:not([data-heading-text]) { display: none; }
  .stApp h1.g-title {
    display: flex; align-items: center; min-height: 44px; box-sizing: border-box;
    padding: 0 calc(3 * var(--tap-width) + 6px) 0 0 !important;
    font-size: clamp(16px, 5vw, 26px);
  }
  .st-key-theme_bar a[href], .st-key-theme_bar button {
    box-sizing: border-box; width: var(--tap-width); height: 44px; justify-content: center;
    padding: 0 !important; margin: 0 !important; vertical-align: middle;
  }
  .st-key-theme_bar a svg { display: block; width: 21px; height: 21px; }
  .st-key-theme_bar a[aria-label="PyPI"] svg {
    width: 24px; height: 24px; filter: var(--pypi-filter);
  }
  .st-key-theme_bar a span, .st-key-theme_bar button p {
    position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%);
  }
  .st-key-theme_bar button { position: relative; }
  .st-key-theme_bar button::before {
    position: absolute; inset: 0; margin: auto;
    content: ""; display: block; width: 21px; height: 21px; background: var(--fg);
    mask: var(--theme-icon) center / contain no-repeat;
  }
  .st-key-theme_dark {
    --theme-icon: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linejoin='round'%3E%3Cpath d='M21 13A9 9 0 0 1 11 3a9 9 0 1 0 10 10Z'/%3E%3C/svg%3E");
  }
  .st-key-theme_light {
    --theme-icon: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round'%3E%3Ccircle cx='12' cy='12' r='4'/%3E%3Cpath d='M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5'/%3E%3C/svg%3E");
  }
}
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding: 0.5rem 1rem 3rem; }
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-val_examples) { gap: 1rem !important; }
  /* Keep every tab reachable, even with large text. */
  [data-testid="stBaseButton-secondary"], [data-testid="stExpander"] summary { min-height: 44px; }
  [data-testid="stTab"] p { font-size: 13px; }
  [data-testid="stTextAreaRootElement"] textarea { font-size: 16px; }
  [data-testid="stTabs"] [role="tablist"] { flex-wrap: wrap; gap: 2px 12px; overflow: visible !important; }
  [data-testid="stTabs"] [role="tablist"] > [role="tab"] { flex: 1 0 40%; justify-content: center; }
  .st-key-val_integration [data-testid="stTabs"] [role="tablist"] > [role="tab"] { flex: 1 0 auto; }
  .g-legend > div { grid-template-columns: 1fr; gap: 4px; }
  .stApp .g-lede { font-size: 14px; margin-bottom: 8px; }
  .g-bar .l { flex-basis: 5.2rem; }
}
</style>
"""

def _svg_defs(k: str) -> str:
    """Keep marker and pattern IDs distinct for the wide and narrow diagrams."""
    return (
        f'<defs><pattern id="gd-grid-{k}" width="16" height="16" patternUnits="userSpaceOnUse">'
        '<circle class="dot" cx="1" cy="1" r="0.9"/></pattern>'
        f'<marker id="gd-arr-{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        'orient="auto-start-reverse"><path class="head" d="M2 1.5 L9 5 L2 8.5"/></marker></defs>'
        f'<rect width="100%" height="100%" fill="url(#gd-grid-{k})"/>'
    )


def _svg_ink(k: str, boxes: list[tuple], arrows: list[str], lines: list[str], loop: str) -> str:
    rects = "".join(f'<rect class="box" x="{x}" y="{y}" width="{w}" height="{h}" rx="6"/>'
                    for x, y, w, h in boxes)
    marked = "".join(f'<path class="ln" d="{d}" marker-end="url(#gd-arr-{k})"/>' for d in arrows)
    plain = "".join(f'<path class="ln" d="{d}"/>' for d in lines)
    back = f'<path class="ln loop" d="{loop}" marker-end="url(#gd-arr-{k})"/>'
    return rects + plain + marked + back


_OUTCOMES = [("Allowed", "w-allow"), ("Redacted", "w-mod"), ("Retried", "w-reask"), ("Blocked", "w-block")]

# Wide: left to right. The three checks run at the same time, so they sit in parallel.
_WIDE = (
    '<svg class="wide" viewBox="0 0 960 290" role="img" aria-label="Check the reply against a schema for JSON, then run enabled checks for '
    'personal data, toxicity and source support. The policy allows, redacts, retries or blocks.">'
    + _svg_defs("w")
    + _svg_ink(
        "w",
        boxes=[(8, 110, 128, 40), (180, 110, 96, 40), (330, 40, 180, 40), (330, 110, 180, 40),
               (330, 180, 180, 40), (566, 110, 96, 40)],
        arrows=["M136 130 L178 130", "M276 130 C303 130 303 60 328 60", "M276 130 L328 130",
                "M276 130 C303 130 303 200 328 200", "M510 130 L564 130"]
        + [f"M662 130 C692 130 692 {y} 722 {y}" for y in (60, 105, 150, 195)],
        lines=["M510 60 C538 60 538 130 564 130", "M510 200 C538 200 538 130 564 130"],
        loop="M792 150 C850 150 850 266 770 266 L150 266 C72 266 72 230 72 154",
    )
    + '<text x="72" y="135" text-anchor="middle">Model answer</text>'
    + '<text x="228" y="135" text-anchor="middle">Schema</text>'
    + '<text class="lbl" x="228" y="170" text-anchor="middle">JSON only</text>'
    + '<text x="420" y="65" text-anchor="middle">Personal data</text>'
    + '<text x="420" y="135" text-anchor="middle">Toxic language</text>'
    + '<text x="420" y="205" text-anchor="middle">Source support</text>'
    + '<text x="614" y="135" text-anchor="middle">Policy</text>'
    + "".join(f'<text class="w {c}" x="730" y="{y}">{w}</text>'
              for (w, c), y in zip(_OUTCOMES, (65, 110, 155, 200)))
    + f'<text class="lbl" x="450" y="256" text-anchor="middle">up to {MAX_RETRIES} retries</text>'
    + "</svg>"
)

# Tall: top to bottom for phones; the three checks sit side by side.
_TALL = (
    '<svg class="tall" viewBox="0 0 360 430" role="img" aria-label="Check the reply against a schema for JSON, then run enabled checks for '
    'personal data, toxicity and source support. The policy allows, redacts, retries or blocks.">'
    + _svg_defs("t")
    + _svg_ink(
        "t",
        boxes=[(110, 12, 140, 40), (130, 84, 100, 40), (24, 168, 94, 52), (133, 168, 94, 52),
               (242, 168, 94, 52), (130, 262, 100, 40)],
        arrows=["M180 52 L180 82", "M180 124 C180 146 71 146 71 166", "M180 124 L180 166",
                "M180 124 C180 146 289 146 289 166", "M180 220 L180 260"]
        + [f"M180 302 C180 318 {x} 318 {x} 334" for x in (45, 135, 225, 315)],
        lines=["M71 220 C71 241 180 241 180 260", "M289 220 C289 241 180 241 180 260"],
        loop="M225 362 C225 398 350 398 350 360 L350 60 C350 32 300 32 252 32",
    )
    + '<text x="180" y="37" text-anchor="middle">Model answer</text>'
    + '<text x="180" y="109" text-anchor="middle">Schema</text>'
    + '<text class="lbl" x="240" y="109">JSON only</text>'
    + "".join(f'<text x="{x}" text-anchor="middle"><tspan x="{x}" y="190">{a}</tspan>'
              f'<tspan x="{x}" y="208">{b}</tspan></text>'
              for x, a, b in ((71, "Personal", "data"), (180, "Toxic", "language"),
                              (289, "Source", "support")))
    + '<text x="180" y="287" text-anchor="middle">Policy</text>'
    + "".join(f'<text class="w {c}" x="{x}" y="352" text-anchor="middle">{w}</text>'
              for (w, c), x in zip(_OUTCOMES, (45, 135, 225, 315)))
    + f'<text class="lbl" x="288" y="418" text-anchor="middle">up to {MAX_RETRIES} retries</text>'
    + "</svg>"
)

PIPELINE_SVG = f'<div class="gd">{_WIDE}{_TALL}</div>'

DECISION_LINES = [
    ("Allowed", GREEN, "Use the returned reply. Check the results for skipped checks."),
    ("Redacted", AMBER, "Use the cleaned reply. Personal data has been removed."),
    ("Retried", FG, f"The model gets up to {MAX_RETRIES} more tries to fix JSON or unsupported claims."),
    ("Blocked", RED, "No reply is returned. Show a fallback, even if a check failed to run."),
]


# ---------------------------------------------------------------------------
# Models / engine (loaded once per process)
# ---------------------------------------------------------------------------
def _make_config(enabled: list[str]) -> PolicyConfig:
    # Source context is optional in this demo, so groundedness is skipped (not failed)
    # when it is empty. The library default is to fail closed.
    # Keep older installs usable while the hosted app refreshes dependencies.
    categories = PolicyConfig().pii_categories
    if hasattr(pii, "OPTIONAL_CATEGORIES"):
        categories.append("bank_account")
        if DETAILS_AVAILABLE:
            categories.extend(DETAILS)
        categories.extend(getattr(pii, "SECRET_CATEGORIES", ()))
        if find_spec("en_core_web_sm") is not None:
            categories.append("person_name")
    return PolicyConfig(
        enabled=enabled,
        pii_categories=categories,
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
        return None, "Set GEMINI_API_KEY in Streamlit secrets or your environment to use Gemini."
    try:
        return GeminiProvider.make_client(key, timeout_s=LLM_TIMEOUT_S), None
    except Exception as exc:
        return None, f"The Gemini client didn't start ({type(exc).__name__})."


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
        # Never keep the original model answer in a preview when it contains
        # detected identifiers or when we could not scan it.
        pii = decision.metadata.get("checks", {}).get("pii", {})
        if pii.get("status") != "passed":
            candidate = decision.output or "Answer withheld."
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


def check_status(name: str, check: dict) -> str:
    """Older engines and saved Streamlit results predate the status field."""
    if check.get("status"):
        return check["status"]
    if check.get("error"):
        return "error"
    counts = check.get("counts", {})
    if name == "groundedness":
        if counts.get("missing_source"):
            return "unverified" if check.get("passed") is False else "skipped"
        if not counts.get("claims_evaluated"):
            return "unverified"
    if name == "pii" and (counts.get("found") or counts.get("undeclared")):
        return "modified"
    return "passed" if check.get("passed") else "failed"


def explain(d: Decision) -> tuple[str, str | None]:
    """(sentence, optional technical detail) for a decision."""
    checks = d.metadata.get("checks", {})
    reason = d.reason or ""
    again = d.action == Action.REASK

    if d.metadata.get("empty_response"):
        return "Enter a model answer to run the checks.", None
    if reason.startswith("internal error in provider"):
        return "The model couldn't be reached, so nothing was shown.", reason.split(": ", 1)[-1]
    if reason.startswith("internal error in "):
        name = CHECK_NAMES.get(reason.removeprefix("internal error in "), "Validation")
        return f"{name} failed to run. Try again or use a fallback.", None
    if reason.startswith("toxic content detected"):
        tox = checks.get("toxicity", {})
        if tox.get("counts", {}).get("implied_threat"):
            return "The answer implies a threat. Remove it and check again.", None
        score, limit = tox.get("score"), tox.get("counts", {}).get("threshold")
        detail = (f"score {score:.2f}, limit {limit} · " if score is not None else "") + \
            f"incident {d.metadata.get('incident_id', '-')}"
        return "The answer contains toxic language. Rewrite it in neutral terms.", detail
    if reason.startswith("schema validation failed"):
        if again:
            return "The answer didn't match the schema. Asked again.", None
        # Schema errors can include user-defined keys. Only surface a numeric offset.
        if reason.startswith("schema validation failed: invalid JSON:"):
            offset = reason.rpartition(" at position ")[2]
            where = f" near character {int(offset) + 1}" if offset.isdecimal() else ""
            if "duplicate key" in reason:
                return "Duplicate JSON key. Keep each key only once.", None
            if "NaN or Infinity" in reason:
                return "Replace NaN or Infinity with a finite JSON number.", None
            hint = ("Use double quotes around every key." if "property name" in reason
                    else "Check the quotes, commas and closing brackets.")
            return f"Invalid JSON{where}. {hint}", None
        return "The JSON doesn't match the schema. Check required fields and value types.", None
    if reason.startswith("PII redaction made"):
        return "Redaction broke the schema. Check which fields accept redacted values.", None
    if d.action == Action.ALLOW:
        passed = sum(check_status(name, c) == "passed" for name, c in checks.items())
        return f"{plural(passed, 'check', 'checks')} passed.", None
    if "groundedness" in reason or reason.startswith("cannot verify against source"):
        g = checks.get("groundedness", {}).get("counts", {})
        if g.get("missing_source"):
            return "Add a source so the claims can be checked.", None
        if g.get("unverified"):
            return "No claims could be checked. Try a complete factual sentence.", None
        n = g.get("ungrounded_count", 0)
        lead = plural(n, "claim isn't", "claims aren't") + " backed by the source"
        detail = (f"lowest support {g['score']:.2f}, needs {g.get('threshold')}"
                  if "score" in g else None)
        return lead + (". Asked again." if again else ". Revise or remove unsupported claims."), detail
    if d.action == Action.MODIFY:
        counts = checks.get("pii", {}).get("counts", {})
        found = counts.get("found", {})
        if counts.get("undeclared"):
            if found:
                return "Removed personal data from both schema fields and extra fields.", None
            return "Removed personal data from fields outside the schema.", None
        return (f"Removed {pii_phrase(found)}." if found else "Removed personal data."), None
    return "No reply was returned. Use a fallback.", None


def check_rows(d: Decision, free_text: bool) -> list[tuple[str, str, str, str, str]]:
    """(mark, mark colour, name, value, note) per check."""
    checks = d.metadata.get("checks", {})
    rows = []
    for name in ALL_CHECKS:
        label = CHECK_NAMES[name]
        if name == "schema" and free_text:
            continue  # Free text has no schema to check.
        c = checks.get(name)
        if c is None:
            if name not in ENGINE.config.enabled:
                rows.append(("–", SUBTLE, label, "off", "Its model didn't load."))
            else:
                rows.append(("–", SUBTLE, label, "not run", "Skipped because the JSON shape check failed."))
            continue
        counts = c.get("counts", {})
        score = c.get("score")
        if check_status(name, c) == "error":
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
            count = sum(found.values()) + sum(counts.get("undeclared", {}).values())
            if count:
                outcome = "removed" if d.action == Action.MODIFY else "found"
                rows.append(("~", AMBER, label, f"{count} {outcome}", PII_COVERAGE))
            else:
                rows.append(("✓", GREEN, label, "no matches", PII_COVERAGE))
        elif name == "toxicity":
            if counts.get("implied_threat"):
                rows.append(("✗", RED, label, "threat", "Location and implied harm detected together."))
                continue
            limit = counts.get("threshold")
            value = f"{score:.3f}" if score is not None else ""
            if c["passed"]:
                rows.append(("✓", GREEN, label, value, f"Below the {limit} limit."))
            else:
                rows.append(("✗", RED, label, value, f"Over the {limit} limit."))
        elif name == "groundedness":
            status = check_status(name, c)
            if status == "unverified":
                why = "No source given." if counts.get("missing_source") else "No claims could be checked."
                rows.append(("!", AMBER, label, "unverified", why))
                continue
            if status == "skipped":
                rows.append(("–", SUBTLE, label, "skipped", "No source given."))
                continue
            total, bad = counts.get("claims_evaluated", 0), counts.get("ungrounded_count", 0)
            value = f"{score:.3f}" if score is not None else ""
            if c["passed"]:
                note = ("The claim is backed by the source." if total == 1
                        else f"All {total} claims are backed by the source.")
                rows.append(("✓", GREEN, label, f"{plural(total, 'claim', 'claims')} checked · {value}", note))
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


def decision_card(d: Decision, *, show_time: bool = False) -> None:
    word, color = DECISION_WORDS[d.action]
    why, detail = explain(d)
    elapsed = ""
    if show_time and "total" in d.timings:
        elapsed = f'<span class="elapsed">{esc(fmt_ms(d.timings["total"] * 1000))}</span>'
    html_block(
        '<div class="g-decision" role="status"><div class="verdict">'
        f'<span class="word" style="color:{color}">{esc(word)}</span>{elapsed}</div>'
        f'<div class="why">{esc(why)}</div>'
        + (f'<div class="g-detail">{esc(detail)}</div>' if detail else "")
        + "</div>"
    )


def checks_panel(d: Decision, free_text: bool) -> None:
    if not d.metadata.get("checks"):
        return
    body = ""
    for mark, color, name, value, sub in check_rows(d, free_text):
        num = " num" if is_number(value) else ""
        body += (f'<div class="g-row"><span class="mark" style="color:{color}">{esc(mark)}</span>'
                 f'<span class="k">{esc(name)}</span><span class="dots"></span>'
                 f'<span class="v{num}">{esc(value)}</span></div>')
        if sub and mark != "✓":
            body += f'<div class="g-sub">{esc(sub)}</div>'
    checks = d.metadata["checks"]
    evaluated = sum(check_status(name, c) in {"passed", "failed", "modified"}
                    for name, c in checks.items())
    label(f"Checks completed · {evaluated} of {len(ALL_CHECKS) - int(free_text)} applicable")
    html_block(f"<div>{body}</div>")


def is_number(value: str) -> bool:
    try:
        float(value)
        return True
    except ValueError:
        return False


def pretty(text: str) -> str:
    """Display only: JSON objects/arrays indented by 2. Anything else is returned unchanged."""
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return text
    if not isinstance(data, (dict, list)):
        return text
    return json.dumps(data, indent=2, ensure_ascii=False)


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
        f'<div class="v num">{esc(fmt_ms(ms))}</div></div>'
        for name, ms, kind in rows
    )
    label(title)
    html_block(f'<div class="g-bars">{body}</div>')


def output_block(title: str, text: str | None) -> None:
    label(title if text is not None else "Fallback")
    if text is None:
        note("No reply returned. Show your fallback instead.")
    else:
        st.code(pretty(text), language=None, wrap_lines=True)


def attempt_row(a: dict) -> None:
    d: Decision = a["d"]
    word, color = DECISION_WORDS[d.action] if a["response"] is not None else DECISION_WORDS[Action.BLOCK]
    scripted = a["model"] == "scripted model"  # no real model time to show
    meta = meta_items(a["model"], "" if scripted else f"model {fmt_ms(a['llm_ms'])}",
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
        with engine:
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


def render_run(res: dict, model_timings: bool = True) -> None:
    final: Decision = res["final"]
    attempts = res["attempts"]
    decision_card(final)
    html_block('<div class="g-meta">' + meta_items(
        plural(len(attempts), "attempt", "attempts"), f"{res['wall_s']:.2f} s") + "</div>")

    first = attempts[0]["response"] if attempts else None
    shown = pretty(final.output) if final.output is not None else None
    if first is not None and shown is not None and pretty(first) == shown:
        output_block("What the user sees", final.output)
    else:
        left, right = st.columns(2, gap="medium")
        with left:
            output_block("First answer", first if first is not None else "No answer.")
        with right:
            output_block("What the user sees", final.output)

    if len(attempts) > 1:
        label("Attempts")
        for a in attempts:
            attempt_row(a)
            if a["response"] is not None:
                with st.expander(f"Answer {a['n']}"):
                    st.code(pretty(a["response"]), language=None, wrap_lines=True)

    checks_panel(final, res["free_text"])
    rows = []
    for a in attempts:
        if model_timings:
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


# Each demo pairs a live prompt with scripted replies. The engine controls retries.
_SAMPLE_REPLIES = {label: reply for label, reply, _, _ in VAL_EXAMPLES}
_SAMPLE_PROMPTS = {label: (question, source) for label, question, source, *_ in ASK_EXAMPLES}
_UNSUPPORTED = _SAMPLE_REPLIES["Made-up facts"]
_SUPPORTED = _SAMPLE_REPLIES["Backed by source"]
_OFFLINE_DEMOS = [
    ("Capital of France", *_SAMPLE_PROMPTS["Capital of France"], [_SAMPLE_REPLIES["Plain answer"]], None),
    ("Fake contact card", *_SAMPLE_PROMPTS["Fake contact card"], [_SAMPLE_REPLIES["Email and phone"]], None),
    ("Backed by source", *_SAMPLE_PROMPTS["Backed by source"], [_SUPPORTED], None),
    ("Corrected on retry", *_SAMPLE_PROMPTS["Strays from source"], [_UNSUPPORTED, _SUPPORTED], None),
    ("Still unsupported", *_SAMPLE_PROMPTS["Strays, source hidden"], [_UNSUPPORTED] * (MAX_RETRIES + 1), None),
    ("Invoice as JSON", *_SAMPLE_PROMPTS["Invoice as JSON"], [GOOD], Invoice),
]


def _select_offline(index: int) -> None:
    st.session_state.update(offline_index=index, offline_menu=False)
    st.session_state.pop("offline_result", None)


@st.fragment
def offline_section() -> None:
    note("Offline demo. Choose a sample prompt to run the checks on scripted replies.")
    left, right = st.columns([5, 6], gap="medium")
    selected = st.session_state.get("offline_index")
    st.session_state.setdefault("offline_menu", True)
    with left:
        run = False
        title = "Sample prompts" if selected is None else _OFFLINE_DEMOS[selected][0]
        with st.expander(title, key="offline_menu", on_change="rerun"):
            with st.container(key="offline_examples", gap="small"):
                for i, (name, _, src, *_) in enumerate(_OFFLINE_DEMOS):
                    unavailable = bool(src) and "groundedness" not in ENGINE.config.enabled
                    if st.button(name, key=f"offline_{i}", width="stretch",
                                 disabled=unavailable, type="primary" if selected == i else "secondary",
                                 on_click=_select_offline, args=(i,)):
                        run = True
        if selected is not None:
            _, question, source, replies, schema = _OFFLINE_DEMOS[selected]
            label("Sample prompt")
            note(question)
            if source:
                with st.expander("Reference text"):
                    note(source)
            if schema is not None:
                with st.expander("JSON schema"):
                    st.code(pretty(INVOICE_SCHEMA), language="json", wrap_lines=True)
    with right:
        if selected is None:
            html_block('<div class="g-decision"><div class="word">Try a prompt</div>'
                       '<div class="why">Choose <strong>Fake contact card</strong> to see how '
                       'the checks hide an email and phone number.</div></div>')
        else:
            progress = st.empty()
            result = st.empty()
            if run:
                with progress.container():
                    st.session_state["offline_result"] = execute_run(
                        schema, FakeProvider(replies), question, source or None, {},
                    )
                progress.empty()
            if st.session_state.get("offline_result"):
                with result.container():
                    render_run(st.session_state["offline_result"], model_timings=False)
    note(_client_note)


DEFAULTS = {
    "ask_prompt": ASK_EXAMPLES[0][1], "ask_source": "", "ask_rag": True,
    "ask_mode": FREE_TEXT, "ask_schema": INVOICE_SCHEMA,
    "val_mode": FREE_TEXT, "val_response": VAL_EXAMPLES[1][1], "val_source": "",
    "val_schema": INVOICE_SCHEMA,
}


def ensure_defaults(prefix: str) -> None:
    """Re-seed widget keys at the start of each fragment run: Streamlit drops the state of a
    widget that was not rendered (e.g. the schema box in free-text mode)."""
    for key, default in DEFAULTS.items():
        if key.startswith(prefix):
            st.session_state.setdefault(key, default)


def _clear_ask() -> None:
    st.session_state.pop("ask_result", None)


def _fill_ask(prompt, source, rag, mode, schema) -> None:
    _clear_ask()
    st.session_state.update(ask_prompt=prompt, ask_source=source, ask_rag=rag,
                            ask_mode=mode, ask_schema=schema)


SCHEMA_HELP = ('A {field: type} map, e.g. {"name": "str", "age": "int", "tags": "list[str]", '
               '"note": "str?"}, or a JSON Schema object.')


@st.fragment
def ask_section() -> None:
    ensure_defaults("ask_")
    left, right = st.columns([5, 6], gap="large")
    with left:
        st.radio("Answer format", [FREE_TEXT, JSON_MODE], key="ask_mode", horizontal=True,
                 on_change=_clear_ask)
        json_mode = st.session_state["ask_mode"] == JSON_MODE
        with st.form("ask_form", border=False):
            st.text_area("Prompt", key="ask_prompt", height=100, max_chars=MAX_PROMPT_CHARS,
                         placeholder="Enter a question for Gemini")
            st.text_area("Source (optional)", key="ask_source", height=90, max_chars=MAX_SOURCE_CHARS,
                         placeholder="Paste reference text for Gemini.")
            st.checkbox("Include the source in the first prompt", key="ask_rag",
                        help="Untick to let the model answer from memory. If it strays from the "
                             "source, it's asked again with the source attached.")
            if json_mode:
                st.text_area("Schema", key="ask_schema", height=80, help=SCHEMA_HELP)
            submitted = st.form_submit_button("Ask", type="primary", width="stretch")

        with st.expander("Try an example"):
            with st.container(horizontal=True, gap="small"):
                for i, ex in enumerate(ASK_EXAMPLES):
                    st.button(ex[0], key=f"ask_ex_{i}", on_click=_fill_ask, args=ex[1:])

    with right:
        if submitted:
            handle_ask()
        elif st.session_state.get("ask_result"):
            render_run(st.session_state["ask_result"])
        else:
            note("Results show up here, one attempt at a time.")


def handle_ask() -> None:
    _clear_ask()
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
        return
    st.session_state["last_ask_click"] = time.time()

    inner = GeminiProvider(client=_client, models=DEFAULT_GEMINI_MODELS, timeout_s=LLM_TIMEOUT_S)
    prompt, kwargs = build_llm_prompt(question, source, st.session_state["ask_rag"], schema)
    res = execute_run(schema, inner, prompt, source, kwargs)
    st.session_state["ask_result"] = res
    render_run(res)


# ---------------------------------------------------------------------------
# Tab: Check a response
# ---------------------------------------------------------------------------
def _clear_validation() -> None:
    st.session_state.pop("val_result", None)


def _fill_validate(resp: str, src: str, mode: str) -> None:
    st.session_state.update(val_response=resp, val_source=src, val_mode=mode)
    if mode == JSON_MODE:
        st.session_state["val_schema"] = INVOICE_SCHEMA
    st.session_state["val_pending"] = True


def render_validation(res: dict) -> None:
    d: Decision = res["decision"]
    decision_card(d, show_time=True)
    output_block("What the user sees", d.output)
    checks_panel(d, res["free_text"])
    stages = {"schema": "JSON shape", "parallel": "Checks"}
    rows = [(name, d.timings[key] * 1000, "") for key, name in stages.items() if key in d.timings]
    if len(rows) > 1:
        bar_chart(rows, "Timings")


API_ENDPOINT = "http://127.0.0.1:8000/v1/validate"
API_SETUP = (
    'python -m pip install "agent-output-guardrails[api]"\n'
    'python -m uvicorn agent_output_guardrails.api:app --host 127.0.0.1 --port 8000 --no-access-log'
)


def integration_panel(res: dict) -> None:
    """Show the last check's Python settings and a safe demo of the default local API."""
    install, code = res["python_example"]
    free_text = res["free_text"]
    # Keep user-defined field names and enum values out of shell commands.
    reply = "Email me at alex@example.com"
    payload = {"candidate": reply} if free_text else {
        "candidate": json.dumps({"message": reply}),
        "schema": {"message": "str"},
    }
    body = json.dumps(payload, indent=2)

    with st.container(key="val_integration"), st.expander("Use in your app"):
        python, api, curl = st.tabs(["Python", "API", "cURL"])
        with python:
            note("Use Python 3.10+. Install the English model before checking names."
                 if "spacy download" in install else
                 "Use Python 3.10+. Models download on first use." if "[ml]" in install else
                 "Use Python 3.10+.")
            st.code(install, language="bash", wrap_lines=True)
            note("Uses your checks and sample data." if free_text else
                 "Uses your checks and schema with sample data. Review the schema before sharing.")
            st.code(code, language="python")

        for tab in (api, curl):
            with tab:
                note("Use Python 3.10+. Keep the server on localhost because it has no authentication.")
                st.code(API_SETUP, language="bash", wrap_lines=True)
                note("By default, the API checks personal data and any schema you send. "
                     "Optional PII categories, toxicity and source checks are off.")
                if tab is api:
                    st.code(f"POST {API_ENDPOINT}", language=None)
                    note("Send this sample as application/json.")
                    st.code(body, language="json")
                else:
                    note("Run in a second terminal with Bash or Zsh.")
                    st.code(
                        f"curl -sS {API_ENDPOINT} \\\n"
                        "  -H 'Content-Type: application/json' \\\n"
                        f"  --data-raw {shlex.quote(body)}",
                        language="bash",
                    )
                note("This example returns “modify” and masks the email. "
                     "If output is null or the request fails, show a fallback.")
                st.markdown(f"[API settings and examples]({REPO_URL}/blob/main/docs/API.md)")


def validation_guide(json_mode: bool) -> None:
    """Preview available checks without implying any have run."""
    guide = {
        "schema": "Check required fields and value types.",
        "pii": "Hide emails, phone numbers and other identifiers. " + PII_COVERAGE,
        "toxicity": "Block replies with insults or threats.",
        "groundedness": "Add a source to check claims against it.",
    }
    rows = "".join(
        f"<div><dt>{esc(CHECK_NAMES[name])}</dt><dd>{esc(hint)}</dd></div>"
        for name, hint in guide.items()
        if name in ENGINE.config.enabled and (json_mode or name != "schema")
    )
    prompt = ("Enter a JSON reply and its schema, then press <strong>Check</strong>." if json_mode else
              "Try the sample or paste a reply, then press <strong>Check</strong>.")
    html_block(f'<div class="g-decision"><div class="word">What gets checked</div>'
               f'<div class="why">{prompt}</div><dl class="g-guide">{rows}</dl></div>')
    with st.container(key="quick_install", gap=None):
        note("Install the core SDK for Python 3.10+")
        st.code(CORE_INSTALL, language="bash", wrap_lines=True)


@st.fragment
def validate_section() -> None:
    ensure_defaults("val_")
    left, right = st.columns([5, 6], gap="large")
    with left:
        st.radio("Answer format", [FREE_TEXT, JSON_MODE], key="val_mode", horizontal=True,
                 on_change=_clear_validation)
        json_mode = st.session_state["val_mode"] == JSON_MODE
        if json_mode:  # the answer box holds JSON now: mono, like the schema box
            html_block("<style>.stApp .st-key-val_response textarea "
                       "{ font-family: var(--mono) !important; }</style>")
        with st.form("validate_form", border=False):
            note("Use sample data only. Keep real credentials and customer details private.")
            st.text_area("Model answer", key="val_response", height=120, max_chars=MAX_RESPONSE_CHARS)
            if json_mode:
                st.text_area("Schema", key="val_schema", height=80, help=SCHEMA_HELP)
            source_enabled = "groundedness" in ENGINE.config.enabled
            st.text_area("Source (optional)", key="val_source", height=80, max_chars=MAX_SOURCE_CHARS,
                         placeholder="Paste reference text to check claims." if source_enabled else
                         "Source checking is unavailable.", disabled=not source_enabled)
            submitted = st.form_submit_button("Check", type="primary", width="stretch")

        pending = st.session_state.pop("val_pending", False)
        if submitted or pending:
            st.session_state["val_examples"] = False
        else:
            st.session_state.setdefault("val_examples", True)
        with st.expander("Try an example", key="val_examples", on_change="rerun"):
            with st.container(horizontal=True, gap="small"):
                for i, (name, resp, src, mode) in enumerate(VAL_EXAMPLES):
                    st.button(name, key=f"val_ex_{i}", on_click=_fill_validate, args=(resp, src, mode))

    with right:
        if submitted or pending:
            spec = st.session_state.get("val_schema", "") if json_mode else None
            schema, err = resolve_schema(st.session_state["val_mode"], spec or "")
            if err:
                st.session_state.pop("val_result", None)
                note(f"That schema doesn't work: {err}", RED)
                return
            source = st.session_state["val_source"] if source_enabled else ""
            source = (source or "").strip()[:MAX_SOURCE_CHARS] or None
            with make_engine(schema) as engine:
                decision = engine.validate(
                    (st.session_state["val_response"] or "")[:MAX_RESPONSE_CHARS], source=source,
                )
            st.session_state["val_result"] = {
                "decision": decision, "free_text": schema is None,
                "python_example": python_example(engine.config, spec, bool(source)),
            }
        res = st.session_state.get("val_result")
        if res:
            render_validation(res)
        else:
            validation_guide(json_mode)

    if res and res.get("python_example"):
        integration_panel(res)


# ---------------------------------------------------------------------------
# Tab: Retry demo (scripted)
# ---------------------------------------------------------------------------
def _select_retry_demo(demo: str) -> None:
    st.session_state["retry_demo"] = demo
    st.session_state.pop("reask_result", None)


@st.fragment
def reask_section() -> None:
    note(f"Scripted model, no network. Up to {MAX_RETRIES} retries.")
    selected = st.session_state.get("retry_demo")
    with st.container(horizontal=True, gap="small"):
        fixed = st.button("Broken, then fixed", key="retry_fixed",
                          type="primary" if selected == "fixed" else "secondary",
                          on_click=_select_retry_demo, args=("fixed",))
        broken = st.button("Always broken", key="retry_broken",
                           type="primary" if selected == "broken" else "secondary",
                           on_click=_select_retry_demo, args=("broken",))
    script = [BAD_JSON, GOOD] if fixed else [BAD_JSON] * (MAX_RETRIES + 1) if broken else None
    # Replace the last verdict before the next scripted run starts streaming.
    progress = st.empty()
    result = st.empty()
    if script:
        with progress.container():
            st.session_state["reask_result"] = execute_run(
                Invoice, FakeProvider(script), "Return the Acme Corp invoice as JSON.", None, {})
        progress.empty()
    if st.session_state.get("reask_result"):
        with result.container():
            render_run(st.session_state["reask_result"], model_timings=False)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Agent output guardrails", layout="wide")


def _set_theme(mode: str) -> None:
    st.session_state["theme"] = mode


@lru_cache(maxsize=2)
def _project_link(name: str, url: str) -> str:
    # GitHub from Simple Icons v13, PyPI from pypi.org/static/images/logo-small.0e0855d0.svg.
    icon = (Path(__file__).parent / "icons" / f"{name.lower()}.svg").read_text(encoding="utf-8").strip()
    return (f'<a href="{url}" target="_blank" rel="noreferrer" aria-label="{name}">'
            f'{icon}<span>{name}</span></a>')


clearance = "" if getattr(st.context, "is_embedded", False) else TOOLBAR_CLEARANCE
html_block(palette_css(st.session_state.get("theme")) + CSS + clearance)
with st.container(key="masthead", gap=None):
    with st.container(key="theme_bar", horizontal=True, gap=None, width="content"):
        html_block(_project_link("GitHub", REPO_URL) + _project_link("PyPI", PYPI_URL))
        for mode in ("light", "dark"):
            st.button(mode.title(), key=f"theme_{mode}", type="tertiary", on_click=_set_theme, args=(mode,))
    html_block('<h1 class="g-title">agent output guardrails</h1>')
    html_block('<p class="g-lede">Catch personal data, broken JSON and unsupported claims in AI replies.</p>')

_warm = warm_state()
_loading = st.empty()
if not _warm["ready"]:
    with _loading.container():
        html_block('<div class="g-loading">Loading the check models. This only happens on the '
                   "first visit and takes 10 to 40 seconds.</div>")
ENGINE, DISABLED = load_engine()
PII_COVERAGE = (
    ("Names use an English model. " if "person_name" in ENGINE.config.pii_categories else "Names off. ")
    + ("Includes labelled bank accounts and secrets." if "password" in ENGINE.config.pii_categories
       else "Bank and secret checks off.")
    + (" Checks labelled addresses, birth dates, customer and employee IDs."
       if DETAILS_AVAILABLE else " Address, birth date and staff/customer ID checks off.")
    + (" Indian-script transliteration is off." if DETAILS_AVAILABLE
       and "person_name" in ENGINE.config.pii_categories and find_spec("anyascii") is None else "")
)
_client, _client_note = load_gemini_client()
_warm["ready"] = True
_loading.empty()

for name, err in DISABLED.items():
    check_name = "Source" if name == "groundedness" else CHECK_NAMES[name]
    note(f"{check_name} check unavailable. The model didn't load ({err}).", AMBER)

tab_validate, tab_ask, tab_reask, tab_how = st.tabs(
    ["Check a response", "Ask a model", "Retry demo", "How it works"])

with tab_ask:
    if _client is None:
        offline_section()
    else:
        note("Gemini receives your prompt and may receive the source during retries.")
        ask_section()

with tab_validate:
    validate_section()

with tab_reask:
    reask_section()

with tab_how:
    note("Check a response runs once. Ask a model and Retry demo can request a corrected reply.")
    html_block(PIPELINE_SVG)
    html_block('<dl class="g-legend">' + "".join(
        f'<div><dt style="color:{color}">{esc(word)}</dt><dd>{esc(text)}</dd></div>'
        for word, color, text in DECISION_LINES) + "</dl>")
    note("Source checks compare claims with the text you provide. Without a source, the playground skips that check.")



@st.fragment
def feedback_section() -> None:
    try:
        sheet = st.secrets.get("feedback")
    except FileNotFoundError:
        sheet = None
    if sheet is None and not feedback.LOCAL_FILE.is_file():
        return

    with st.container(key="feedback_panel"):
        if st.session_state.get("feedback_sent"):
            note("Thanks for the feedback!", GREEN)
            return
        panel = st.empty()
        with panel.expander("Share feedback"):
            note("Only your answers here are saved. Leave out private data and model replies.")
            with st.form("feedback_form", border=False):
                rating = st.radio("How was the playground? (required)", feedback.RATINGS,
                                  index=None, horizontal=True, key="fb_rating")
                interest = st.radio("Would you use the Python SDK in your app?", feedback.INTEREST,
                                    index=None, horizontal=True, key="fb_interest")
                comments = st.text_area("What worked or didn’t? (optional)", max_chars=600,
                                        height=80, key="fb_comments")
                requests = st.text_input("What would you improve or add? (optional)",
                                         max_chars=300, key="fb_requests")
                contact = st.text_input("Email or handle for a follow-up (optional)",
                                        max_chars=120, key="fb_contact")
                submitted = st.form_submit_button("Send feedback")
            if not submitted:
                return
            if not rating:
                st.warning("Pick an overall rating to send feedback.")
                return
            try:
                feedback.save_feedback(sheet, rating, comments, requests, interest, contact)
            except Exception:
                # Provider errors can include private data. Never echo them.
                st.error("Couldn’t confirm delivery. Your answers are still here. Please try again later.")
                return
            st.session_state["feedback_sent"] = True
        with panel.container():
            note("Thanks for the feedback!", GREEN)


feedback_section()
