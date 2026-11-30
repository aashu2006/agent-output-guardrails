### LLD for agent-output-guardrails

How the code is actually built. The HLD says what exists and why; this doc matches the current source.

**Repo structure**

```
agent-output-guardrails/
├── src/guardrails/
│   ├── __init__.py          # public exports
│   ├── results.py           # GuardrailResult
│   ├── base.py              # Guardrail ABC: check() wraps _check()
│   ├── aggregator.py        # AggregatedResults
│   ├── policy.py            # Action, Decision, PolicyEngine
│   ├── engine.py            # GuardrailEngine: validate() + run(), from_yaml(), decision log
│   ├── reask.py             # ReaskEngine, repair prompt, delimiter sanitizer
│   ├── providers.py         # LLMProvider ABC, FakeProvider, GeminiProvider
│   ├── schema_builder.py    # build_model(): field map / JSON Schema -> Pydantic model
│   ├── config.py            # PolicyConfig, PolicyConfig.from_yaml()
│   └── checks/
│       ├── schema.py        # SchemaValidator, extract_fenced_json
│       ├── pii.py           # PIIScanner, _redact_text
│       ├── toxicity.py      # ToxicityScanner (unitary/toxic-bert)
│       └── groundedness.py  # GroundednessChecker (MiniLM + DeBERTa NLI)
├── config/
│   └── default.yaml         # every PolicyConfig setting at its code default
├── benchmarks/
│   ├── latency_bench.py     # latency harness, p50/p95 per stage
│   ├── groundedness_eval.py # accuracy / precision / recall on hand-labelled pairs
│   └── data/                # groundedness_eval.json (30 tuning items), groundedness_heldout.json (15)
├── examples/
│   └── demo.py
├── tests/
│   ├── conftest.py          # --run-slow option, skips @pytest.mark.slow by default
│   ├── test_schema.py  test_pii.py  test_toxicity.py  test_groundedness.py
│   ├── test_policy.py  test_engine.py  test_reask.py  test_benchmarks.py
│   ├── test_free_text.py  test_schema_builder.py  test_gemini_provider.py
│   ├── test_config.py  test_logging.py  test_groundedness_eval.py
│   ├── test_toxicity_model.py  test_groundedness_model.py   # real models, slow
│   └── redteam/             # adversarial cases: PII, toxicity, schema, groundedness, re-ask
├── deploy/streamlit/        # demo app
├── docs/                    # HLD.md, LLD.md, RESULTS.md
└── pyproject.toml           # extras: dev (pytest, pyyaml), ml (transformers, torch), llm (google-genai), config (pyyaml)
```

**GuardrailResult (results.py)**

```python
class GuardrailResult(BaseModel):
    guardrail: str
    passed: bool
    error: bool = False                     # True only when the check crashed
    score: float | None = None
    reason: str | None = None
    transformed_output: str | None = None   # PII's redacted version
    metadata: dict = Field(default_factory=dict)
```

There is no MODIFIED status: "modify" means `passed=True` with `transformed_output` set.

**Crash-safe contract (base.py)**

```python
class Guardrail(ABC):
    name: str
    def check(self, candidate, context=None) -> GuardrailResult:   # never raises
        try:
            return self._check(candidate, context)
        except Exception as e:
            return GuardrailResult(guardrail=self.name, passed=False, error=True,
                                   reason=f"internal error: {type(e).__name__}")
    @abstractmethod
    def _check(self, candidate, context=None) -> GuardrailResult: ...
```

- Checks implement `_check()`. Callers use `check()`.
- Any exception, including a model that can't load, becomes `error=True`, and policy blocks on it.
- Checks only detect. They never mutate the candidate and never call the LLM. Redaction is proposed through `transformed_output`.
- Metadata holds counts, scores, flags and indices only, never raw text or PII values.

**SchemaValidator (checks/schema.py)**

- `json.loads` on the raw text first, with an `object_pairs_hook` that rejects duplicate keys and hooks that reject `NaN`, `Infinity`, `-Infinity` and floats that overflow (`1e999`). Valid JSON is never altered, even when a string value contains a code fence.
- Only if that parse fails, and `strip_markdown=True` (the default): `extract_fenced_json()` looks for exactly one fenced block and parses its body. Zero or several fences means fail.
- Then `schema.model_validate`.
- Failure reasons:
  - `invalid JSON: <msg> at position <n>`
  - `invalid JSON: duplicate key detected` (the key name is never echoed)
  - `invalid JSON: NaN or Infinity is not allowed`
  - field errors as `loc: msg`, with `metadata["errors"]` holding only `loc`, `msg` and `type` (no rejected input values)
- Success: `metadata = {"parsed": ..., "validated_json": model_dump_json(), "fence_stripped": bool, "prose_outside_fence": bool}`. Undeclared keys are dropped by Pydantic, so neither `parsed` nor `validated_json` holds them.

**PIIScanner (checks/pii.py)**

| Category | Detection | Replacement |
|---|---|---|
| card | 13-19 digits (spaces/dashes), Luhn must pass | `[REDACTED_CARD]` |
| aadhaar | 4-4-4 digits | `[REDACTED_ID]` |
| phone | contiguous 10 digits (+91/0 prefix); `(ddd) ddd-dddd`; separated forms (`9 8 7 ...`, `98765 43210`, `987.654.3210`) must start with 6-9 | `[REDACTED_PHONE]` |
| email | `@`, `[at]`/`(at)`/`[dot]`/`(dot)`, worded `x at y dot com` (alphabetic TLD) | `[REDACTED_EMAIL]` |
| pan | `AAAAA9999A`; lowercase or mixed case needs a valid holder-type 4th letter or a nearby keyword (pan/tax/id) | `[REDACTED_ID]` |
| ip | exactly four dotted octets, not part of a longer dotted run | `[REDACTED_IP]` |

- Dict order is priority. On overlapping matches the earlier category wins, so a card isn't half-matched as a phone number.
- Matching runs on a copy with zero-width characters removed. Spans are mapped back and redacted in the original, so ZWJ emoji survive.
- With `context["parsed"]`, keys and string values are redacted recursively. `context["outside_text"]` (prose around a fence) is scanned and counted too.
- With `parsed`, the whole raw candidate is also scanned. Raw count minus declared-and-prose count, per category, is PII that sat in undeclared fields. It never ships (those fields are dropped) but is reported as `undeclared`.
- `transformed_output = json.dumps(cleaned)` when anything was found, declared or undeclared, so the decision is MODIFY.
- Without `parsed`, the raw candidate is redacted.
- Always `passed=True`. `metadata = {"found": {category: count}, "undeclared"?: {category: count}}`.

**ToxicityScanner (checks/toxicity.py)**

- Model: `unitary/toxic-bert`, a HuggingFace pipeline with `top_k=None`, sigmoid outputs (multi-label), truncation at 512 and `batch_size=16`. It loads lazily, or you can inject a `classifier`.
- Texts scored: every string value of the parsed JSON. If there are none, the raw candidate is scored.
- Each text is split into 64-token windows with 16 overlapping, cut from the original text via tokenizer offsets. Without offsets it falls back to 48-word windows with 12 overlapping.
- All windows go through one classifier call.
- Per window, the score is the max over the toxic sublabels (`toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`). The check score is the max over all windows.
- `passed = score < threshold` (default 0.8). Output with unrecognised labels raises, which becomes an error result and then BLOCK.

**GroundednessChecker (checks/groundedness.py)**

1. **No source.** With `on_missing_source="block"` (the default) the result is `passed=False`, reason "no source provided…", `metadata["missing_source"]=True`. With `"skip"` the result is `passed=True` and `skipped="no_source"`.
2. **Split.** Strings come from `parsed` (or the raw candidate) and are split into sentences, keeping abbreviations, decimals and initials together.
3. **Claim filter.** Questions are skipped. Anchored leading filler ("Sure, here is the answer:", "Based on the provided context,") is stripped and the rest is checked. A sentence is skipped only if it is entirely chatter (greetings, thanks, "let me know if…", "I hope this helps", "feel free to…") or shorter than 4 words.
4. **Windows.** The source is split into sentences, then into overlapping windows of `window_sentences`=2 consecutive sentences (stride 1). A window over 200 words (text with no sentence breaks) is cut into 200-word chunks with 40 words of overlap. `window_sentences=None` restores the old 200-word chunks. Why 2: the xsmall NLI model calls almost anything "neutral" against a 3+ sentence premise, and 1-sentence windows lose what pronouns refer to (numbers in [RESULTS.md](RESULTS.md)). Ranking covers all windows; the optional `max_source_chunks` cap sets `source_truncated=True` when it applies.
5. **Embed.** One batched call to `embedder(claims, chunks) -> sim matrix`. The default is `all-MiniLM-L6-v2` loaded with plain transformers (mean pooling + L2 normalisation, the same recipe as its sentence-transformers config, without pulling in scipy/sklearn/pandas), encoding chunks once and claims once. If it can't load, it raises; there is no lexical fallback.
6. **Cosine only rejects.** Per claim, from the top `top_k`=3 chunks, only those with sim ≥ `t_low` (0.35) go to NLI. If none qualify, the claim scores 0.0 and NLI is skipped. High cosine never auto-accepts.
7. **NLI.** All (chunk, claim) pairs go through one batched call to `cross-encoder/nli-deberta-v3-xsmall` with `text`/`text_pair` input. The entailment probability is the pair's score, and a claim's score is the max over its chunks.
8. **Aggregate.** Score = min over claims, `passed = score >= t_ground` (0.7).
9. **Metadata** holds only counts, indices and scores: `sentences_total`, `sentences_skipped`, `skipped_sentence_indices`, `claims_evaluated`, `ungrounded_count`, `ungrounded_indices`, `details[{sentence_index, best_sim, action, score, chunks_evaluated}]`, `source_chunks_total`, `source_chunks_ranked`, `source_truncated`.

**AggregatedResults (aggregator.py)**

`results` list, `get(name)`, and `transformed_output` (the first non-None `transformed_output`). It makes no decisions.

**Policy (policy.py)**

```python
class Action(str, Enum): ALLOW, MODIFY, REASK, BLOCK

class Decision(BaseModel):
    action: Action
    reason: str
    output: str | None = None          # set for ALLOW / MODIFY only
    timings: dict[str, float] = {}     # schema, parallel, policy, total (+ total_run from run())
    metadata: dict                      # whitelisted summary, see below
```

`PolicyEngine.decide(agg, candidate, retries_left=0)` applies the first matching rule:

1. Any result with `error=True` → BLOCK `internal error in <check>`.
2. Toxicity failed → BLOCK `toxic content detected: incident_id=<8 hex>`. Never re-asked.
3. Schema failed → REASK if `retries_left > 0`, else BLOCK `schema validation failed: …`.
4. Groundedness failed:
   - missing source → BLOCK
   - otherwise → REASK if `retries_left > 0`, else BLOCK `cannot verify against source: …`
5. `transformed_output` present → MODIFY with the redacted output.
6. Otherwise → ALLOW with `output` = the text the engine passed in (validated model JSON in schema mode, the raw text in free-text mode).

`Decision.metadata` is `{"checks": {name: {"passed", "error", "score"?, "counts"?}}, "incident_id"?}`, plus `attempts` from `run()`.

- `counts` keeps only numeric and bool metadata values, plus `{category: int}` maps such as PII `found`.
- Parsed values, lists and strings never reach the decision.

**GuardrailEngine.validate() (engine.py)**

1. `SchemaValidator.check(candidate)` always runs first. It is timed as `schema`.
2. Choose what ships: always the validated model's JSON (`model_dump_json`, compact), never the raw candidate. Undeclared fields and prose around a fence never ship. If a fence was stripped, the prose around it is passed to PII as `outside_text`.
3. Stage 2, in a `ThreadPoolExecutor(max_workers=3)` and timed as `parallel`:
   - **Schema passed:** each check in `config.enabled` runs. PII gets `{parsed, outside_text}`, toxicity gets `{parsed}`, and groundedness gets `{source, parsed}`, where source is the `source` argument or `context["source"]`.
   - **Schema failed:** toxicity and PII (if enabled) still run on the raw text, so toxic output is blocked rather than re-asked.
4. `policy.decide(...)`, timed as `policy`, then `total`.
5. On MODIFY, the redacted JSON goes back through the schema (`model_validate_json(...).model_dump_json()`), so ALLOW and MODIFY ship the same shape. If redaction breaks a field constraint (e.g. `max_length` shorter than `[REDACTED_EMAIL]`), the result is BLOCK `PII redaction made the output invalid for the schema`.

**Free-text mode (schema=None)**

- `GuardrailEngine(schema=None)` sets `engine.free_text = True`. There is no schema gate.
- PII, toxicity and groundedness (whichever are enabled) run in parallel on the raw text. No `schema` timing.
- PII MODIFY ships the redacted text, not JSON.
- Groundedness with no source is not run at all: it is reported as `passed=True`, `skipped`, `missing_source` (no BLOCK, regardless of `groundedness_on_missing_source`).
- Re-ask can only come from groundedness here. The repair prompt asks for a corrected plain-text answer instead of schema-adherent JSON.

**Custom schemas (schema_builder.py)**

- `build_model(spec)` takes a dict or JSON text and returns a Pydantic model for `GuardrailEngine(schema=...)`.
- Simple field map: `str`, `int`, `float`, `bool`, `list`, `dict`, `list[<type>]`, nested `{field: type}` maps and `[{...}]` lists of maps. A trailing `?` makes a field optional.
- JSON Schema: `string/integer/number/boolean/array/object/null`, `enum`, nested objects, `"type": [..., "null"]`. `$ref`, `anyOf` and `oneOf` are rejected.
- Every built model (nested ones too) has `allow_inf_nan=False`, so NaN and Infinity fail float fields even when passed in as Python floats.
- Limits: 50 fields, depth 5, 10,000 characters. Field names must be identifiers. Every problem raises `SchemaSpecError` with a message that is safe to show to users.
- `sample_instance(model)` builds a placeholder instance (used by the demo's offline provider).

**GuardrailEngine.run() and ReaskEngine (engine.py, reask.py)**

- `run()` requires `provider=`; without one it raises `ValueError` before any call.
- A fresh `ReaskEngine(provider, max_retries=config.max_retries)` is created per call, so retry state is per request.
- Loop: `provider.complete(prompt)`, then `validate(..., retries_left=reask.retries_left)`. On REASK with budget left, it builds a repair prompt, calls the provider again and validates the new response through the full pipeline.
- Budget: one shared count. With `max_retries=2` there are at most 3 provider calls; after that policy returns BLOCK.
- The previous response is always PII-redacted (`_redact_text`) before it goes into the repair prompt.
- Any provider exception (first call or a re-ask) → BLOCK `internal error in provider: <ExcType>`. Nothing escapes `run()`.
- The final decision carries `metadata["attempts"]` (re-asks used) and `timings["total_run"]`.
- Repair prompt layout: original prompt, then `[VALIDATION FEEDBACK]` (the policy reason), then `[PREVIOUS RESPONSE]`, then a correction instruction, then `[REFERENCE CONTEXT]` with the source when given.
- Feedback, previous response and source are all sanitized: any bracketed header-like token in any case (`[Reference Context]`, `[SYSTEM]`) is rewritten to `(…)`, so untrusted text can't spoof the section headers.

**Providers (providers.py)**

- `LLMProvider.complete(prompt, **kwargs) -> str` is the only method.
- `FakeProvider(responses)` returns scripted responses in FIFO order, records `history` and `call_count`, and raises `RuntimeError` once it runs out.
- Tests and the demo use only `FakeProvider`, so there are no network calls.
- `GeminiProvider` (optional `[llm]` extra, google-genai SDK):
  - Models are tried in order (`DEFAULT_GEMINI_MODELS`, cheapest first). 429 and 404 move to the next model at once. 5xx and timeouts get `retries_per_model` short retries with exponential backoff, then move on. Other errors (400/401/403) raise straight away. An empty or safety-filtered answer moves to the next model.
  - When every model fails it raises `ProviderError`, which `run()` turns into BLOCK.
  - The key comes from `api_key` or `GEMINI_API_KEY`. It goes to the SDK client only, and is never stored on the object, logged, or put in an error. Logs carry model name, status code and attempt number only.
  - `client=` injects a mocked client, so the tests make no network calls.

**Config (config.py)**

```python
class PolicyConfig(BaseModel):
    enabled: list[str] = ["schema", "pii"]           # schema always runs
    pii_categories: list[str] = ["email", "phone", "aadhaar", "pan", "card", "ip"]  # not wired yet
    groundedness_threshold: float = 0.7
    groundedness_t_low: float = 0.35
    groundedness_on_missing_source: Literal["block", "skip"] = "block"
    toxicity_threshold: float = 0.8
    max_retries: int = 2
    log_decisions: bool = False
```

- Plain Pydantic object. Built in code, or from YAML:
  - `PolicyConfig.from_yaml(path)` reads a flat mapping with the same keys. Missing keys keep the code defaults. An empty file means all defaults.
  - Unknown keys raise `ValueError` (so a typo can't silently do nothing). Bad values raise Pydantic's `ValidationError`.
  - `GuardrailEngine.from_yaml(path, schema=None, **kwargs)` = `GuardrailEngine(schema, config=PolicyConfig.from_yaml(path), **kwargs)`.
- `config/default.yaml` lists every setting at its code default. A test checks it equals `PolicyConfig()`.
- PyYAML is imported lazily, so the core package needs only Pydantic. Without it, `from_yaml` raises an `ImportError` that names the `[config]` extra.

**Decision logging (engine.py)**

- Off by default. It needs `log_decisions: true` and a handler at INFO on the `guardrails.decisions` logger. The package adds a `NullHandler` to `guardrails`, so nothing prints unless the app configures logging.
- One JSON line per decision. `validate()` logs each call; `run()` logs every attempt (REASK lines, then the final one) under one `request_id`, plus a line for a provider failure.
- Fields: `event`, `request_id` (the caller's, or a random hex), `mode` (`json`/`text`), `attempt`, `decision`, `failed_checks`, `reason_codes`, `timings_ms`, and `incident_id` on toxicity blocks. The same dict is on the record as `extra["guardrail_decision"]` for structured handlers.
- Reason codes: `schema_invalid`, `toxic`, `ungrounded`, `missing_source`, `<check>_error`, `provider_error`, `pii_redacted`, `groundedness_skipped_no_source`, `all_passed`.
- Built only from the whitelisted `Decision.metadata` summary and timings. The candidate, prompt, source, reason strings and PII values are never logged. `test_logging.py` feeds PII, toxic text, prompts and sources through every path and checks none of it shows up.
- Logging never changes a decision.

**Benchmark (benchmarks/latency_bench.py)**

- `build_engine()` enables PII, toxicity and groundedness. An ML stage is skipped with a reason if its packages or HF-cached models are missing; nothing is downloaded.
- `run_latency_benchmark()` warms up on every payload, then reports end-to-end p50/p90/p95/p99 and p50/p95 for `schema`, `parallel`, `policy` and `total`.
- Run it with `python3 -m benchmarks.latency_bench`.

**Groundedness eval (benchmarks/groundedness_eval.py)**

- `data/groundedness_eval.json`: 30 hand-labelled items. 10 supported, 10 contradicted (wrong number, negation, wrong name), 10 unsupported. Half the sources are 1–2 sentences, half 3–4.
- Runs `GroundednessChecker()` with the real models on each (answer, source). Positive class = ungrounded. A check error counts as a positive prediction, because the engine blocks on errors.
- Reports accuracy, precision, recall and the confusion matrix overall, by item type and by source size. `--verbose` prints per-item scores.
- `data/groundedness_heldout.json`: 15 more items on new topics (5/5/5, mostly paragraph sources), written after the window size was picked and never used for tuning. Run with `--data benchmarks/data/groundedness_heldout.json`.
- Numbers are in [RESULTS.md](RESULTS.md).

**Tests**

- The default suite uses fake models and `FakeProvider`.
- `@pytest.mark.slow` tests (real toxic-bert and groundedness models, plus the wall-clock p95 < 200ms check) run only with `--run-slow`.
- Red-team misses are `xfail(strict=True)` with a one-line reason. If a fix lands, the test XPASSes and fails the run, so the marker has to be removed.

**Running it**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"          # pytest + pyyaml
pip install -e ".[ml]"           # real models: toxic-bert, MiniLM, DeBERTa NLI
pip install -e ".[llm]"          # Gemini provider (needs GEMINI_API_KEY)
pip install -e ".[config]"       # YAML config outside of dev

python3 examples/demo.py         # sections needing models are skipped if [ml] is not installed
python3 -m pytest tests/         # fast suite, no models
python3 -m pytest tests/ --run-slow   # adds real-model tests; first run downloads the models
python3 -m benchmarks.latency_bench --requests 100 --target-p95 200
python3 -m benchmarks.groundedness_eval   # needs [ml]
streamlit run deploy/streamlit/app.py     # demo app, from the repo root
```

Turning on decision logs (`log_decisions: true` in the YAML file):

```python
import logging
logging.basicConfig(level=logging.INFO)
engine = GuardrailEngine.from_yaml("my_config.yaml", schema=MySchema)
```

```json
{"event": "guardrail_decision", "request_id": "3f2a...", "mode": "json", "attempt": 0, "decision": "modify", "failed_checks": [], "reason_codes": ["pii_redacted"], "timings_ms": {"schema": 0.03, "parallel": 21.4, "policy": 0.03, "total": 21.5}}
```
