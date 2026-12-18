# Docs

[Python quickstart](../README.md) · [Local API](API.md) · [How it works](HLD.md) · [Technical reference](LLD.md)

Reuse one engine across requests. Show `decision.output` for `allow` and `modify`. If it’s `None`, show a fallback. See the [structured reply example](../examples/quickstart.py) and [default checks](../config/default.yaml).

In the [playground](https://agent-output-guardrails.streamlit.app/?embed=true), open **Use in your app** after a check to copy a Python, API or cURL example.

The [service guide](PRODUCTION.md) covers async requests, ordered batches, custom identifiers and migration notes for SDK 2.2.0.

## Personal data

The [category table](LLD.md#personal-data) lists the 11 defaults and 14 opt-ins. SDK 2.1.0 added names, bank accounts and eight secret categories. [Addresses, birth dates and staff or customer IDs](#labelled-personal-data) require SDK 2.2.0 or later. For [secrets](#secrets) alone, skip the name model. For names, install the SDK and model once.

```bash
python -m pip install "agent-output-guardrails[ner]>=2.1.0"
python -m spacy download en_core_web_sm
```

```python
from agent_output_guardrails import GuardrailEngine, PolicyConfig

config = PolicyConfig(pii_categories=[
    *PolicyConfig().pii_categories, "person_name", "bank_account"
])
with GuardrailEngine(config=config) as engine:
    print(engine.validate("Mohan Sharma spent 20$ on Saridon.").output)
    # [PERSON_NAME] spent 20$ on Saridon.
    print(engine.validate("Bank account number: 12345678901").output)
    # Bank account number: [REDACTED_BANK_ACCOUNT]
```

- A category list replaces the defaults. Keep the expansion above to retain email and phone checks. For bank accounts alone, install the SDK without extras and omit `"person_name"`.
- The [English spaCy model](https://huggingface.co/spacy/en_core_web_sm) runs locally. The first scan loads it. Scans share a model and run one at a time. If enabled and unavailable, the checker errors and the engine blocks. Test your own languages and inputs before relying on it. [Synthetic results](RESULTS.md#name-detection) show misses and false positives.
- Bank checks require labels like `bank account`, `account number`, `acct` or `a/c`. A generic account number can also identify a non-bank account. Bare digits can still trigger existing phone, card or Aadhaar rules. Use strings for account fields in JSON. An incompatible schema blocks redacted output.
- For the local playground, install the checkout with `.[ml,llm,ner]` and Streamlit, install the model as above, then run `python -m streamlit run deploy/streamlit/app.py`. The playground shows which optional categories are active.

### Expanded coverage in 2.2.0

- The same `phone`, `ip` and `upi` switches now cover common international numbers starting with `+`, IPv6 literals and additional payment handles. A VPA label allows unfamiliar handles such as `VPA: demo@newbank`. Test existing policies against [the changed matches](../CHANGELOG.md#220) before upgrading.
- For the new name checks, run `python -m pip install "agent-output-guardrails[ner]>=2.2.0"` and install the English model as above. The model checks short contact phrases in extra contexts, including `I spoke with Manish Bhat this morning.` and `Isha se baat hui.` A whole phrase must get a PERSON prediction to add a mask. A small list of given names triggers extra NER checks. Common place names and support terms limit false alarms. These hints can miss names that double as places, and unfamiliar single names still slip through. The extra includes AnyAscii for local transliteration of selected Indian scripts. Without it, the transliteration step is skipped. [See the measured limits](RESULTS.md#name-generalization).

### Optional local engines

SDK 2.2.0 supports an [experimental ONNX CPU backend](BENCHMARKS.md#standalone-onnx). The default install still requires only Pydantic. For concurrent requests, `GuardrailEngine(check_workers=4)` lets the shared pool run four checks at once. The default is two. More workers also use more CPU and memory. [Measure with your own workload](RESULTS.md#standalone-onnx-load-test).

To try a separate model for Indian names, install the ML dependencies, [download the pinned files](BENCHMARKS.md#india-name-challenge) and point the loader to that directory. The example keeps the normal PII categories enabled and replaces the spaCy detector for this scanner only.

```python
from agent_output_guardrails import GuardrailEngine, PolicyConfig
from agent_output_guardrails.checks.indic_ner import load_indic_detector

config = PolicyConfig(
    enabled=["pii"],
    pii_categories=[*PolicyConfig().pii_categories, "person_name"],
)
detect = load_indic_detector("../indic-ner")
with GuardrailEngine(config=config, name_detector=detect) as engine:
    decision = engine.validate("Call Priya Sharma today.")
```

CPU is the default. For a Mac with PyTorch MPS support, use `load_indic_detector("../indic-ner", device="mps")`. This keeps FP32 weights and moves only the name model to the GPU. For lower latency on MPS, add `fp16=True` to that call. Reduced precision can change predictions near a decision boundary. Check redactions on your own traffic before enabling it. The loader raises if MPS is unavailable. A failed inference blocks the reply. [Run the four-caller benchmark](BENCHMARKS.md#apple-gpu-for-names) before choosing a device.

Load once per process. This detector blocks on inputs over 512 model tokens per scanned string. It uses the model's PERSON labels only. For structured replies, the scanner groups up to eight distinct normalized JSON keys and values per inference call. By default each request has its own batch. To share one MPS detector across concurrent calls, the fastest tested configuration was:

```python
detect = load_indic_detector("../indic-ner", device="mps", fp16=True, batch_requests=True)
```

This combines up to four queued groups of short fields in one inference. Each field stays a separate sequence. A model error blocks all requests in that batch. Leave batching off if requests require separate inference calls.

See the [comparison and limitations](RESULTS.md#india-name-challenge). A custom `name_detector` must return ordered, disjoint character offsets as half-open pairs on the supplied text. Exceptions and invalid offsets block the decision. The scanner passes normalized text to this callable, so use a trusted local implementation.

### Labelled personal data

Run `python -m pip install "agent-output-guardrails>=2.2.0"`. These four checks run locally with no extra dependencies. Enable each independently.

```python
from agent_output_guardrails import GuardrailEngine, PolicyConfig

config = PolicyConfig(pii_categories=[
    *PolicyConfig().pii_categories, "address", "dob", "customer_id", "employee_id"
])
with GuardrailEngine(config=config) as engine:
    print(engine.validate("Home address: Flat 4B, Sample Heights, Pune 411001.").output)
    # Home address: [REDACTED_ADDRESS].
    print(engine.validate("DOB: 29 February 2000. Order date: 2025-03-14.").output)
    # DOB: [REDACTED_DOB]. Order date: 2025-03-14.
    print(engine.validate("Customer ID: CUST-4402. Employee ID: EMP-1702.").output)
    # Customer ID: [REDACTED_CUSTOMER_ID]. Employee ID: [REDACTED_EMPLOYEE_ID].
```

- **Address** looks for context like `home address`, `lives at` or a JSON field such as `street_address`. Use a numbered street or unit. A city line ending in a five- or six-digit postal code can follow directly or after one more street line. Bare cities, unlabelled streets and other multiline layouts can slip through. A labelled business address can also match. Separate neighbouring fields with a semicolon or newline.
- **Birth date** looks for context like `DOB`, `born on` or `date_of_birth`. It checks calendar dates through today, including ISO dates, day-first and US numeric dates, and English month names. It skips standalone dates and two-digit years.
- **Customer and employee IDs** require a label or field such as `clientId`, `customer_id`, `emp_id` or `staff number`. IDs need 3–64 characters including a digit. Bare order numbers are outside these rules. A long numeric ID can still trigger another enabled check.
- Use string fields that accept the replacement tokens. A strict date schema can block the redacted reply. These policies omit the previous reply from retries and use generic schema validation feedback.

## Secrets

Install with `python -m pip install "agent-output-guardrails>=2.1.0"`. All eight secret checks run locally without extra packages. Enable them together or add individual [category names](LLD.md#personal-data) to `pii_categories`.

```python
from agent_output_guardrails import GuardrailEngine, PolicyConfig, SECRET_CATEGORIES

config = PolicyConfig(pii_categories=[*PolicyConfig().pii_categories, *SECRET_CATEGORIES])
with GuardrailEngine(config=config) as engine:
    result = engine.validate("Order 7341 is ready. Your OTP is 123456. API_KEY=synthetic_example")
    print(result.output)
    # Order 7341 is ready. Your OTP is [REDACTED_OTP]. API_KEY=[REDACTED_API_KEY]
```

- In text, explicit assignments such as `password="two words"` work best. Unquoted passwords can stop at spaces, commas or semicolons. Unquoted API keys and access tokens usually need at least 12 characters. Some distinctive prefixes also match without labels.
- For structured output, supply a schema. The scanner masks matching string fields, including nested ones. A redacted number that must stay an integer blocks the reply. Numeric codes can lose leading zeros during conversion, so use strings.
- Ambiguous labels can hide harmless values. Unfamiliar tokens, encoded values and secrets split across fields can escape detection. This checks replies only. Prompts and sources still go to the provider. Use synthetic data in the playground.
- With any secret category enabled, retries omit the previous reply and use generic feedback for schema field errors. See the [synthetic test results](RESULTS.md#secret-detection).

## Enable ML

```bash
python -m pip install "agent-output-guardrails[ml]"
```

Enable `toxicity` or `groundedness` in `PolicyConfig`. Models download on first use. Groundedness blocks replies without a source by default. The playground skips that check when the source is missing.

## Run the checks

From the repo root, install the local code and run the tests.

```bash
python -m pip install -e ".[dev,api]"
python examples/quickstart.py
python -m pytest -q
python -m benchmarks.pii_eval
python -m benchmarks.latency_bench --core-only --requests 100 --target-p95 5

# With the ml extra and cached models
HF_HUB_OFFLINE=1 python -m pytest -q --run-slow
HF_HUB_OFFLINE=1 python -m benchmarks.latency_bench --require-all --requests 100 --target-p95 100
HF_HUB_OFFLINE=1 python -m benchmarks.latency_bench --api --require-all --requests 100 --target-p95 150
HF_HUB_OFFLINE=1 python -m benchmarks.latency_bench --require-all --requests 300 --workers 4 --target-p95 200
HF_HUB_OFFLINE=1 python -m benchmarks.toxicity_batch
```

[Benchmark guide](BENCHMARKS.md) · [Results](RESULTS.md) · [Release guide](RELEASE.md) · [Changelog](../CHANGELOG.md) · [Apache 2.0](../LICENSE)

### Optional business context and CPU names

Pass `organization_context=True` to `load_indic_detector` to suppress predicted person spans inside explicit business fields or business phrases. This is off by default. A sole proprietor's name or a person entered in a company field can be left visible. Keep the default for sensitive workloads. Ambiguous contacts can still be masked. [See the separate evaluation sets](RESULTS.md#organization-context).

For CPU inference, [export the FP32 model](BENCHMARKS.md#cpu-name-experiments) and install the ML and ONNX extras. The experimental CPU loader uses the raw PERSON head by default. In the local checkout, it also accepts `organization_context=True` with the same privacy trade-offs as the PyTorch detector. It accepts the same `name_detector` slot in the engine.

```python
from agent_output_guardrails.checks.indic_onnx import load_onnx_names

detect = load_onnx_names("../indic-ner", "../name-cpu", threads=6, batch_requests=True)
```

For a fixed JSON schema, pass its Pydantic model class as `schema=` to reuse predictions for known field labels. Only use a static, application-defined class. Unrecognized fields still run through the detector. Queued batching shares failure outcomes across grouped requests. Disable it for strict request isolation.
