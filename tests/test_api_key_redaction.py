import json
import logging

import pytest
from pydantic import BaseModel

from agent_output_guardrails import GuardrailEngine, PolicyConfig
from agent_output_guardrails.checks.pii import PIIScanner
from agent_output_guardrails.providers import FakeProvider

SAMPLE = "synthetic_0123456789+abc/def=="
MASK = "[REDACTED_API_KEY]"


@pytest.mark.parametrize("template", [
    "API key: {}.", "API key: {}...", "export SERVICE_API_KEY='{}'", "X-API-Key: {}",
    'apiKey = "{}"', "api_\u200bkey={}; next", ' api-key: `{}`',
])
def test_labelled_key(template):
    result = PIIScanner(["api_key"]).check(template.format(SAMPLE))
    assert result.transformed_output == template.format(MASK)
    assert result.metadata == {"found": {"api_key": 1}}


@pytest.mark.parametrize("text", [
    SAMPLE, "How do I reset my API key?", "api_key_enabled=true", "apiKey: disabled",
    "API key: <insert value>", "API_KEY=[REDACTED_API_KEY]", "notapikey=" + SAMPLE,
    "API keys: documentation", "API key:\nPlease contact support.",
])
def test_avoid_unrelated_text(text):
    result = PIIScanner(["api_key"]).check(text)
    assert result.passed and result.transformed_output is None


def test_opt_in_priority_and_logging(caplog):
    text = "API_KEY=synthetic_1234\u200b56789012-extra, email demo@example.com"
    assert PIIScanner().check("API_KEY=synthetic_example").transformed_output is None
    assert PIIScanner([*PolicyConfig().pii_categories, "api_key"]).check(
        "API_KEY=" + SAMPLE
    ).transformed_output == "API_KEY=" + MASK
    config = PolicyConfig(pii_categories=[*PolicyConfig().pii_categories, "api_key"], log_decisions=True)
    caplog.set_level(logging.INFO, logger="agent_output_guardrails.decisions")
    with GuardrailEngine(config=config) as engine:
        decision = engine.validate(text)
    assert decision.output == f"API_KEY={MASK}, email [REDACTED_EMAIL]"
    assert caplog.records and "synthetic" not in caplog.text + str(decision.metadata)


def test_structured_fields_and_retry():
    class Reply(BaseModel):
        settings: dict[str, str]

    payload = {"settings": {"apiKey": "short", "SERVICE_API_KEY": SAMPLE, "key_id": "keep"}}
    provider = FakeProvider(["API_KEY=" + SAMPLE, json.dumps(payload)])
    with GuardrailEngine(Reply, provider=provider, config=PolicyConfig(pii_categories=["api_key"])) as engine:
        decision = engine.run("Return settings.")
    assert provider.call_count == 2 and SAMPLE not in provider.history[1]
    assert json.loads(decision.output)["settings"] == {
        "apiKey": MASK, "SERVICE_API_KEY": MASK, "key_id": "keep"
    }
    assert decision.metadata["checks"]["pii"]["counts"] == {"found": {"api_key": 2}}
