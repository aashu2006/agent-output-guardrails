# Docs

[Python quickstart](../README.md) · [Local API](API.md) · [How it works](HLD.md) · [Technical reference](LLD.md)

Reuse one engine across requests. Show `decision.output` for `allow` and `modify`. If it’s `None`, show a fallback. See the [structured reply example](../examples/quickstart.py) and [default checks](../config/default.yaml).

In the [playground](https://agent-output-guardrails.streamlit.app), open **Use in your app** after a check to copy a Python, API or cURL example.

## Personal data

The [category table](LLD.md#personal-data) lists the 11 defaults and 10 opt-ins. The opt-ins require this checkout and are unavailable in PyPI 2.0.0. For [secrets](#secrets) alone, skip the name model. For names, run these commands from the project root.

```bash
python -m pip install -e ".[ner]"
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

- A category list replaces the defaults. Keep the expansion above to retain email and phone checks. For bank accounts alone, install the checkout without extras and omit `"person_name"`.
- The [English spaCy model](https://huggingface.co/spacy/en_core_web_sm) runs locally. The first scan loads it. Scans share a model and run one at a time. If enabled and unavailable, the checker errors and the engine blocks. Test your own languages and inputs before relying on it. [Synthetic results](RESULTS.md#name-detection) show misses and false positives.
- Bank checks require labels like `bank account`, `account number`, `acct` or `a/c`. A generic account number can also identify a non-bank account. Bare digits can still trigger existing phone, card or Aadhaar rules. Use strings for account fields in JSON. An incompatible schema blocks redacted output.
- For the local playground, install the checkout with `.[ml,llm,ner]` and Streamlit, install the model as above, then run `python -m streamlit run deploy/streamlit/app.py`. The playground shows which optional categories are active. The hosted app still pins SDK 2.0.0.

## Secrets

Install this checkout with `python -m pip install -e .`. All eight secret checks run locally without extra packages. Enable them together or add individual [category names](LLD.md#personal-data) to `pii_categories`.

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
python -m benchmarks.latency_bench --core-only --requests 100 --target-p95 5

# With the ml extra and cached models
HF_HUB_OFFLINE=1 python -m pytest -q --run-slow
HF_HUB_OFFLINE=1 python -m benchmarks.latency_bench --require-all --requests 100 --target-p95 50
```

[Results](RESULTS.md) · [Release guide](RELEASE.md) · [Changelog](../CHANGELOG.md) · [Apache 2.0](../LICENSE)
