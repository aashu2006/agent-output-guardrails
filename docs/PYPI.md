# agent output guardrails

I check AI replies before users see them. I redact personal data, validate JSON and flag toxic or unsupported answers.

[Try the playground](https://agent-output-guardrails.streamlit.app/?embed=true) · [Read the docs](https://github.com/aashu2006/agent-output-guardrails#readme)

## Try it

Use Python 3.10+ in a fresh virtual environment. The default checks run locally without an API key or model download.

```bash
python -m pip install agent-output-guardrails
```

```python
from agent_output_guardrails import GuardrailEngine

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

For [async validation, ordered batches and custom patterns](https://github.com/aashu2006/agent-output-guardrails/blob/main/docs/PRODUCTION.md), see the service guide.

## Optional checks

- **Personal data** — The default scanner checks 11 identifier types. See [optional personal data and secret checks](https://github.com/aashu2006/agent-output-guardrails/blob/main/docs/README.md#personal-data) for setup and version requirements.
- **JSON** — Pass a Pydantic model as `schema`. [See the example](https://github.com/aashu2006/agent-output-guardrails/blob/main/examples/quickstart.py).
- **Toxicity and source checks** — Install `agent-output-guardrails[ml]` and enable the checks in `PolicyConfig`. Models download on first use.
- **Local API** — Install `agent-output-guardrails[api]` and follow the [server guide](https://github.com/aashu2006/agent-output-guardrails/blob/main/docs/API.md).

Checks can miss personal data or block valid replies. [See the test results and known limits](https://github.com/aashu2006/agent-output-guardrails/blob/main/docs/RESULTS.md).
