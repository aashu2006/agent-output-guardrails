### agent-output-guardrails

Checks every LLM response for schema, PII, toxicity and groundedness, then allows, redacts, re-asks or blocks it.

Live demo: https://agent-output-guardrails.streamlit.app

**install**

```bash
pip install -e ".[dev]"     # add ml for the real models, llm for Gemini, config for YAML
```

**usage**

```python
from pydantic import BaseModel
from guardrails import GuardrailEngine
class Reply(BaseModel): text: str
engine = GuardrailEngine.from_yaml("config/default.yaml", schema=Reply)
d = engine.validate('{"text": "Mail me at ravi@example.com"}')   # modify, {"text":"Mail me at [REDACTED_EMAIL]"}
```

**docs**

[Results](docs/RESULTS.md) · [HLD](docs/HLD.md) · [LLD](docs/LLD.md)

**team**

Akshat Patil, Soumya. Mentor: Hamdaan Ali.
