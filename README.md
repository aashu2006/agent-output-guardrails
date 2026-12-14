# agent-output-guardrails

Check an AI response before it reaches your users. Redact personal data, validate JSON, flag toxic language or check claims against a source.

[Try the playground](https://agent-output-guardrails.streamlit.app) · [Results](docs/RESULTS.md) · [Changelog](CHANGELOG.md)

## Try it locally

From the repo root, with Python 3.10 or newer, run `python -m pip install -e ".[dev]"`.

```python
from guardrails import GuardrailEngine

engine = GuardrailEngine()
decision = engine.validate("Email me at ravi@example.com")
print(decision.output)  # Email me at [REDACTED_EMAIL]
```

Use `decision.output` for `allow` and `modify`. If the engine blocks a response, show your own fallback.

## Pick your checks

PII redaction runs by default. Pass a Pydantic model as `schema` to validate JSON. For YAML settings, see [default.yaml](config/default.yaml).

Toxicity and source checks need `python -m pip install -e ".[ml]"`. The first run downloads the models.

```python
from guardrails import GuardrailEngine, PolicyConfig

config = PolicyConfig(enabled=["pii", "groundedness"])
engine = GuardrailEngine(config=config)
decision = engine.validate("90 days.", source="Refunds take 7 days.")
print(decision.action.value)  # block
```

With groundedness enabled, a missing source blocks the answer by default. The playground skips that check instead.

## Run the checks

```bash
python -m pytest -q
python -m benchmarks.latency_bench --core-only --requests 100 --target-p95 5

# With cached models
HF_HUB_OFFLINE=1 python -m pytest -q --run-slow
HF_HUB_OFFLINE=1 python -m benchmarks.latency_bench --require-all --requests 100 --target-p95 50
```

To run the playground, install Streamlit alongside the ML extra and run `python -m streamlit run deploy/streamlit/app.py`. Gemini is optional. Use sample data when trying the hosted demo.

[How it works](docs/HLD.md) · [Technical reference](docs/LLD.md)

Built by Akshat Patil and Soumya. Mentored by Hamdaan Ali.
