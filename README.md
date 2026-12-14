# agent-output-guardrails

Check an AI response before it reaches your users. Redact personal data, validate JSON, flag toxic language or check claims against a source.

[Try the playground](https://agent-output-guardrails.streamlit.app) · [Results](docs/RESULTS.md) · [Changelog](CHANGELOG.md)

## Try it locally

From the repo root, use Python 3.10 or newer. No API key or model download needed.

```bash
python -m pip install .
python examples/quickstart.py
```

The [example](examples/quickstart.py) checks three JSON replies using one engine.

```text
Your refund is on the way.
Email [REDACTED_EMAIL] for help.
Answer unavailable.
```

For plain text, pass your model’s reply straight to the engine.

```python
from guardrails import GuardrailEngine

with GuardrailEngine() as engine:
    decision = engine.validate("Email me at alex@example.com")

print(decision.output if decision.output is not None else "Answer unavailable.")
```

Only `allow` and `modify` return output. If a check blocks the reply, show your fallback.

## Use HTTP

```bash
python -m pip install ".[api]"
python -m uvicorn guardrails.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Open [interactive docs](http://127.0.0.1:8000/docs) or try this in another terminal.

```bash
curl http://127.0.0.1:8000/v1/validate \
  -H 'Content-Type: application/json' \
  -d '{"candidate":"Email me at alex@example.com"}'
```

The local API runs PII and optional JSON validation by default. It has no authentication. Keep it on localhost. [API examples and settings](docs/API.md)

## Pick your checks

PII redaction runs by default. Pass a Pydantic model as `schema` to validate JSON. For YAML settings, see [default.yaml](config/default.yaml).

Toxicity and source checks need `python -m pip install -e ".[ml]"`. The first run downloads the models.

```python
from guardrails import GuardrailEngine, PolicyConfig

config = PolicyConfig(enabled=["pii", "groundedness"])
with GuardrailEngine(config=config) as engine:
    decision = engine.validate("90 days.", source="Refunds take 7 days.")
print(decision.action.value)  # block
```

With groundedness enabled, a missing source blocks the answer by default. The playground skips that check instead.

Reuse one engine across requests. Call `engine.close()` after the last request or use a `with` block. For repeated sources, see [embedding cache](docs/LLD.md#embedding-cache).

## Run the checks

```bash
python -m pip install -e ".[dev,api]"
python -m pytest -q
python -m benchmarks.latency_bench --core-only --requests 100 --target-p95 5

# With cached models
HF_HUB_OFFLINE=1 python -m pytest -q --run-slow
HF_HUB_OFFLINE=1 python -m benchmarks.latency_bench --require-all --requests 100 --target-p95 50
```

## Copy a playground check

```bash
python -m pip install ".[ml]" streamlit
python -m streamlit run deploy/streamlit/app.py
```

Choose **Check a response**, run an example and open **Use in Python**. The snippet includes the active checks and any JSON schema. It uses sample answers and source text. Review your schema before sharing. Gemini is optional.

[How it works](docs/HLD.md) · [Technical reference](docs/LLD.md)

Built by Akshat Patil and Soumya. Mentored by Hamdaan Ali.
