### agent output guardrails

I check AI replies before users see them. Redact personal data, validate JSON, flag toxic language and check claims against a source.

[Playground](https://agent-output-guardrails.streamlit.app) · [API](docs/API.md) · [Results](docs/RESULTS.md) · [Changelog](CHANGELOG.md)

**Try it locally**

Run from the repo root with Python 3.10+. No API key or model download needed.

```bash
python -m pip install .
python examples/quickstart.py
```

```python
from guardrails import GuardrailEngine

with GuardrailEngine() as engine:
    decision = engine.validate("Email me at alex@example.com")

print(decision.output if decision.output is not None else "Answer unavailable.")
# Email me at [REDACTED_EMAIL]
```

Reuse one engine across requests. Only `allow` and `modify` return output. Use a fallback for blocked replies.

**Pick your checks**

- **Personal data** is redacted by default. [See all 11 categories](config/default.yaml).
- **JSON** validation runs when you pass a Pydantic model as `schema`. [Example](examples/quickstart.py)
- **Toxicity and source checks** need `python -m pip install ".[ml]"`. Models download on first use. When source checking is enabled, a missing source blocks the reply by default. The playground skips that check.

After a [playground](https://agent-output-guardrails.streamlit.app) check, open **Use in your app**. Python uses your checks and schema. API and cURL use sample data with the default local server.

**Use HTTP**

```bash
python -m pip install ".[api]"
python -m uvicorn guardrails.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Keep it on localhost. The API has no authentication. [Try it](http://127.0.0.1:8000/docs) · [Examples and settings](docs/API.md)

**Run the checks**

```bash
python -m pip install -e ".[dev,api]"
python -m pytest -q
python -m benchmarks.latency_bench --core-only --requests 100 --target-p95 5

# With cached models
HF_HUB_OFFLINE=1 python -m pytest -q --run-slow
HF_HUB_OFFLINE=1 python -m benchmarks.latency_bench --require-all --requests 100 --target-p95 50
```

[How it works](docs/HLD.md) · [Technical reference](docs/LLD.md)

![Orange cat swatting a bug](docs/cat.gif)
