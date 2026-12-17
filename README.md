### agent output guardrails

I check AI replies before users see them. I redact personal data, validate JSON and flag toxic or unsupported answers.

[Playground](https://agent-output-guardrails.streamlit.app/?embed=true) · [PyPI](https://pypi.org/project/agent-output-guardrails/) · [Docs](docs/README.md)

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
- Mask [eight types of secrets](docs/README.md#secrets) locally with v2.1.0.
- Test [addresses, dates of birth and customer or employee IDs](docs/README.md#labelled-personal-data) from the local checkout (unreleased).
- Try [optional names and labelled bank accounts](docs/README.md#personal-data) in v2.1.0.
- Validate [JSON replies](examples/quickstart.py) with Pydantic.
- [Enable ML](docs/README.md#enable-ml) to flag toxicity or check claims against a source.

[**Use HTTP**](docs/API.md) · [**Run the checks**](docs/README.md#run-the-checks) · [**Local benchmarks**](docs/BENCHMARKS.md)

![Orange cat swatting a bug](docs/cat.gif)
