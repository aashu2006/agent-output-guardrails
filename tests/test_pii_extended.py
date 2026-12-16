import json

import pytest
from pydantic import BaseModel

from agent_output_guardrails import GuardrailEngine, PolicyConfig
from agent_output_guardrails.checks import pii
from agent_output_guardrails.providers import FakeProvider

MOHAN = "Mohan Sharma spent 20$ on Saridon."
PRIYA = "You can reach Priya Sharma at priya.sharma@example.com or call her on +91 98765 43210."
BANK = "[REDACTED_BANK_ACCOUNT]"


def extended(*categories):
    return PolicyConfig(pii_categories=[*PolicyConfig().pii_categories, *categories])


def test_defaults_stay_light(monkeypatch):
    monkeypatch.setattr(pii, "_name_model", lambda: pytest.fail("unexpected model load"))
    assert not pii.OPTIONAL_CATEGORIES.intersection(PolicyConfig().pii_categories)
    assert pii.PIIScanner().check(MOHAN + " Bank account: 123456789").transformed_output is None
    assert pii.PIIScanner().check(PRIYA).transformed_output.startswith("You can reach Priya Sharma at")


@pytest.mark.parametrize("label,number", [
    ("Bank account:", "123456789"), ("a/c no.", "98765 43210"),
    ("Your bank account is:", "12345678901"), ("A/C No. is:", "00123456789"),
    ("Account number is", "1234-5678-9012"), ("Acct #", "4111111111111111"),
    ("bank_account =", "123456789012345678"), ("Account No:", "1234\u200b56789"),
])
def test_account_priority(label, number):
    result = pii.PIIScanner(extended("bank_account").pii_categories).check(f"{label} {number}.")
    assert result.transformed_output == f"{label} {BANK}."
    assert result.metadata == {"found": {"bank_account": 1}}


@pytest.mark.parametrize("text", ["Order 123456789012", "Account balance 123456789",
                                  "Account no: 12345678", "Bank account: 1234567890123456789",
                                  "Bank account: 123456789@upi", "123456789", PRIYA])
def test_account_requires_context(text):
    result = pii.PIIScanner(["bank_account"]).check(text)
    assert result.passed and result.transformed_output is None


def test_account_fields():
    data = {"rows": [{"account_number": 123456789}, {"bank_account": "00123\u200b45678"}]}
    result = pii.PIIScanner(["bank_account"]).check(json.dumps(data), {"parsed": data})
    assert json.loads(result.transformed_output)["rows"] == [
        {"account_number": BANK}, {"bank_account": BANK}]


def test_account_schema_and_retries():
    class Record(BaseModel):
        bank_account: int

    provider = FakeProvider(["Bank account: 123456789", '{"bank_account":123456789}'])
    with GuardrailEngine(Record, provider=provider, config=extended("bank_account")) as engine:
        decision = engine.run("Return a record.")
    assert decision.action.value == "block" and decision.output is None
    assert provider.call_count == 2 and "123456789" not in provider.history[1]


def test_names_fail_closed(monkeypatch):
    def missing():
        raise ImportError(MOHAN)

    monkeypatch.setattr(pii, "_name_model", missing)
    with GuardrailEngine(config=extended("person_name")) as engine:
        decision = engine.validate(MOHAN)
    assert decision.action.value == "block" and decision.output is None
    assert "Mohan" not in str(decision)


def test_name_offsets_and_json_key_collision(monkeypatch):
    monkeypatch.setattr(pii, "_person_spans", lambda s: [(0, len(s), "person_name")])
    scanner = pii.PIIScanner(["person_name"])
    assert scanner.check("Mo\u200bhan Sharma").transformed_output == "[PERSON_NAME]"
    assert scanner.check("{}", {"parsed": {"A": 1, "B": 2}}).error


@pytest.mark.slow
def test_real_name_model(caplog):
    pytest.importorskip("en_core_web_sm")
    config = extended("person_name", "bank_account")
    config.log_decisions = True
    caplog.set_level("INFO", logger="agent_output_guardrails.decisions")
    with GuardrailEngine(config=config) as engine:
        assert engine.validate(MOHAN).output == "[PERSON_NAME] spent 20$ on Saridon."
        decision = engine.validate(PRIYA)
        assert decision.output == (
            "You can reach [PERSON_NAME] at [REDACTED_EMAIL] or call her on [REDACTED_PHONE]."
        )
        assert "Priya" not in str(decision.metadata)
        assert engine.validate("Bank account: 12345678901").output == f"Bank account: {BANK}"
        assert caplog.records
        for value in ("Mohan", "Priya", "priya.sharma", "98765", "12345678901"):
            assert value not in caplog.text
        assert engine.validate("Acme Corp is based in New Delhi.").output == "Acme Corp is based in New Delhi."


def test_fenced_json_names_use_decoded_fields(monkeypatch):
    def spans(s):
        assert "{" not in s
        return [(0, len(s), "person_name")] if s == "Mohan Sharma" else []

    monkeypatch.setattr(pii, "_person_spans", spans)

    class Record(BaseModel):
        customer: str

    text = r'{"customer":"Mohan Sharma","extra":"Mohan Sharm\u0061"}'
    with GuardrailEngine(Record, config=extended("person_name")) as engine:
        decision = engine.validate(f"```json\n{text}\n```")
    assert json.loads(decision.output) == {"customer": "[PERSON_NAME]"}
    assert decision.metadata["checks"]["pii"]["counts"] == {
        "found": {"person_name": 1}, "undeclared": {"person_name": 1}
    }
