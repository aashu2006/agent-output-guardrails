import json
import logging

import pytest
from pydantic import BaseModel, field_validator

from agent_output_guardrails import FakeProvider, GuardrailEngine, PIIScanner, PolicyConfig, SECRET_CATEGORIES
from benchmarks.secret_cases import CONTROLS, POSITIVES


def policy():
    return PolicyConfig(pii_categories=[*PolicyConfig().pii_categories, *SECRET_CATEGORIES], log_decisions=True)


@pytest.mark.parametrize("category,template,value", POSITIVES)
def test_secret_exact_and_isolated(category, template, value):
    text = template.format(value)
    for categories in ([category], policy().pii_categories):
        scanner = PIIScanner(categories)
        result = scanner.check(text)
        assert result.transformed_output == template.format(f"[REDACTED_{category.upper()}]")
        assert result.metadata == {"found": {category: 1}}
        again = scanner.check(result.transformed_output)
        assert again.passed and again.transformed_output is None


@pytest.mark.parametrize("text", CONTROLS)
def test_controls(text):
    result = PIIScanner(list(SECRET_CATEGORIES)).check(text)
    assert result.passed and result.transformed_output is None


def test_separate_categories_and_defaults():
    assert not set(SECRET_CATEGORIES).intersection(PolicyConfig().pii_categories)
    text = "password: sample, pin: 1010, cvv: 999"
    assert PIIScanner().check(text).transformed_output is None
    assert PIIScanner(["pin"]).check(text).transformed_output == "password: sample, pin: [REDACTED_PIN], cvv: 999"


def test_nested_secret_fields_and_extra_fields(caplog):
    class Reply(BaseModel):
        items: list[dict[str, str]]

    fields = {"apiKey": "short", "password": "secret words", "refresh_token": "demo",
              "otp": "123456", "pin": "0012", "cvv": "012", "privateKey": "data",
              "connectionString": "test string"}
    caplog.set_level(logging.INFO, logger="agent_output_guardrails.decisions")
    text = json.dumps({"items": [fields], "extra": {"password": "secret words"}})
    with GuardrailEngine(Reply, config=policy()) as engine:
        decision = engine.validate(text)
    assert decision.action.value == "modify"
    assert set(json.loads(decision.output)["items"][0].values()) == {
        f"[REDACTED_{cat.upper()}]" for cat in SECRET_CATEGORIES
    }
    assert decision.metadata["checks"]["pii"]["counts"] == {
        "found": dict.fromkeys(SECRET_CATEGORIES, 1), "undeclared": {"password": 1}
    }
    assert caplog.records and "secret words" not in caplog.text + str(decision)


def test_no_raw_code_when_schema_requires_int():
    class Reply(BaseModel):
        otp: int

    with GuardrailEngine(Reply, config=policy()) as engine:
        decision = engine.validate('{"otp":123456}')
    assert decision.action.value == "block" and decision.output is None
    assert "123456" not in str(decision)


def test_custom_schema_error_cannot_replay_secret(caplog):
    class Reply(BaseModel):
        password: str

        @field_validator("password")
        @classmethod
        def reject(cls, value):
            raise ValueError(f"invalid {value}")

    caplog.set_level(logging.INFO, logger="agent_output_guardrails.decisions")
    provider = FakeProvider(['{"password":"synthetic-sensitive"}'] * 3)
    with GuardrailEngine(Reply, provider=provider, config=policy()) as engine:
        decision = engine.run("Return a JSON reply.")
    assert decision.action.value == "block" and decision.output is None and provider.call_count == 3
    assert "synthetic-sensitive" not in str(provider.history) + str(decision) + caplog.text


def test_default_summary_does_not_treat_numeric_json_as_counts():
    class Reply(BaseModel):
        order: int

    with GuardrailEngine(Reply) as engine:
        decision = engine.validate('{"order":234567}')
    assert decision.action.value == "allow"
    assert "234567" not in str(decision.metadata)
    assert "parsed" not in decision.metadata["checks"]["schema"]["counts"]
