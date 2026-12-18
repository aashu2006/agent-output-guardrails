### agent output guardrails

I check AI replies before users see them. I redact personal data, validate JSON and flag toxic or unsupported answers.

[Playground](https://agent-output-guardrails.streamlit.app/?embed=true) · [PyPI](https://pypi.org/project/agent-output-guardrails/) · [Docs](docs/README.md)

https://github.com/user-attachments/assets/b3002c04-b4c5-4fb9-93c3-dc1afc00a0a0

**Try it in your app**

Python 3.10+ · No API key or model download needed.

```bash
python -m pip install agent-output-guardrails
```

```python
from agent_output_guardrails import GuardrailEngine

with GuardrailEngine() as engine:
    decision = engine.validate("Email alex@example.com")

print(decision.output if decision.output is not None else "Answer unavailable.")
```

```text
Email [REDACTED_EMAIL]
```

**Pick your checks**

- Redact [11 identifier types](docs/LLD.md) by default, including email and phone numbers.
- Mask [eight types of secrets](docs/README.md#secrets) locally.
- Test [addresses, dates of birth and customer or employee IDs](docs/README.md#labelled-personal-data) with v2.2.0.
- Try [optional names and labelled bank accounts](docs/README.md#personal-data).
- [Validate async requests and batches](docs/PRODUCTION.md) or add custom redaction rules.
- Validate [JSON replies](examples/quickstart.py) with Pydantic.
- [Enable ML](docs/README.md#enable-ml) to flag toxicity or check claims against a source.

[**Use HTTP**](docs/API.md) · [**Run the checks**](docs/README.md#run-the-checks) · [**Local benchmarks**](docs/BENCHMARKS.md)

![Orange cat swatting a bug](docs/cat.gif)
