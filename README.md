# agent output guardrails

I check AI replies before users see them. I redact personal data, validate JSON and flag toxic or unsupported answers.

[Playground](https://agent-output-guardrails.streamlit.app) · [API](docs/API.md) · [Results](docs/RESULTS.md) · [Changelog](CHANGELOG.md) · [Apache 2.0](LICENSE)

## Try it in your app

Use Python 3.10+ in a virtual environment. This installs a tested snapshot straight from GitHub. No clone, API key or ML models needed.

```bash
python -m pip install https://github.com/aashu2006/agent-output-guardrails/archive/01d7b951375022b0b8ffe946f59dd346447e7313.zip
```

```python
from guardrails import GuardrailEngine

with GuardrailEngine() as engine:
    for reply in ["Your refund is on its way.", "Email alex@example.com", ""]:
        decision = engine.validate(reply)
        safe_reply = decision.output if decision.output is not None else "Answer unavailable."
        print(decision.action.value, safe_reply)
```

```text
allow Your refund is on its way.
modify Email [REDACTED_EMAIL]
block Answer unavailable.
```

Replace the sample replies with your model output. Reuse one engine and send `safe_reply` to the user. If validation fails, keep the fallback.

## From the repo

Run these from the repo root to try [structured replies](examples/quickstart.py).

```bash
python -m pip install .
python examples/quickstart.py
```

## Pick your checks

- **Personal data** is redacted by default. [See all 11 categories](config/default.yaml).
- **JSON** validation runs when you pass a Pydantic model as `schema`. [Example](examples/quickstart.py)
- **Toxicity and source checks** need `python -m pip install ".[ml]"`. Models download on first use. When source checking is enabled, a missing source blocks the reply by default. The playground skips that check.

After a [playground](https://agent-output-guardrails.streamlit.app) check, open **Use in your app**. Python uses your checks and schema. API and cURL use sample data with the default local server.

## Use HTTP

From the repo root, run

```bash
python -m pip install ".[api]"
python -m uvicorn guardrails.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Keep it on localhost. The API has no authentication. [Try it](http://127.0.0.1:8000/docs) · [Examples and settings](docs/API.md)

## Run the checks

```bash
python -m pip install -e ".[dev,api]"
python -m pytest -q
python -m benchmarks.latency_bench --core-only --requests 100 --target-p95 5

# With cached models
HF_HUB_OFFLINE=1 python -m pytest -q --run-slow
HF_HUB_OFFLINE=1 python -m benchmarks.latency_bench --require-all --requests 100 --target-p95 50
```

[How it works](docs/HLD.md) · [Technical reference](docs/LLD.md) · [Versions, licenses and releases](docs/RELEASE.md)

![Orange cat swatting a bug](docs/cat.gif)
