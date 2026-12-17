import json

import pytest
from pydantic import BaseModel, field_validator

from agent_output_guardrails import GuardrailEngine, PIIScanner, PolicyConfig
from agent_output_guardrails.providers import FakeProvider

ADDRESS = "[REDACTED_ADDRESS]"
DOB = "[REDACTED_DOB]"


@pytest.mark.parametrize("label,value", [
    ("DOB:", "2000-02-29"), ("D.O.B. is", "31/12/1999"), ("Date of birth:", "12.03.1998"),
    ("She was born on", "15 August 1997"), ("Birthdate =", "May 23rd, 2001"),
    ("Birthday:", "12/31/1999"), ("date_of_birth:", "1-Sept-2000"),
    ("DOB:", "20\u200b00-02-29"),
])
def test_dob_context_and_calendar(label, value):
    result = PIIScanner(["dob"]).check(f"{label} {value}. Keep this.")
    assert result.transformed_output == f"{label} {DOB}. Keep this."
    assert result.metadata == {"found": {"dob": 1}}


@pytest.mark.parametrize("label,value", [
    ("Home address:", "Flat 4B, Sample Heights, Pune 411001"),
    ("She lives at", "221B Baker Street, London NW1 6XE"),
    ("Residential address is", "12/3 MG Road, Bengaluru, Karnataka 560001"),
    ("Address:", "123 Main St., Austin, TX 78701"),
    ("Street address:", "42 Example St, Apt 5, Austin, TX 78701"),
    ("Address:", "12 MG Ro\u200bad, Pune"),
    ("I live at", "House No. 23, Sector 15, Noida"),
])
def test_single_line_address(label, value):
    result = PIIScanner(["address"]).check(f"{label} {value}. Keep this.")
    assert result.transformed_output == f"{label} {ADDRESS}. Keep this."
    assert result.metadata == {"found": {"address": 1}}


@pytest.mark.parametrize("text", [
    "The order shipped on 2020-03-18.", "DOB: 1900-02-29", "DOB 31/04/2000",
    "DOB: 2001-13-10", "DOB: 2999-01-01", "DOB: 03/02/99", "DOB 2001-04-12-3",
    "Date of birth: 29 February 2001", "Birthday party on 1 July 2000",
    "Please address 3 issues with road safety.", "DOB: 1990-05/12",
    "Please address 3 issues on the roadmap.", "Address: 123456", "IP address: 192.0.2.1",
    "Home address: unavailable", "Shipping address: Pune", "Meet at 12 Main Street.",
    "Email address: support@example.com", "We live at home.", "Order #12, Main Road",
])
def test_near_misses(text):
    result = PIIScanner(["address", "dob"]).check(text)
    assert result.passed and result.transformed_output is None


def test_opt_in_and_independent():
    text = "Address: 12 Sample Road; DOB: 2000-02-29."
    assert PIIScanner().check(text).transformed_output is None
    assert PIIScanner(["address"]).check(text).transformed_output == f"Address: {ADDRESS}; DOB: 2000-02-29."
    assert PIIScanner(["dob"]).check(text).transformed_output == f"Address: 12 Sample Road; DOB: {DOB}."
    assert PIIScanner(["address", "dob"]).check(f"Address: {ADDRESS}; DOB: {DOB}.").transformed_output is None


def test_multiple_details_and_summary(caplog):
    text = "Address: 12 Sample Road, user@example.org; DOB: 12/09/1999. Born on 2000-01-01."
    config = PolicyConfig(pii_categories=["address", "email", "dob"], log_decisions=True)
    caplog.set_level("INFO", logger="agent_output_guardrails.decisions")
    with GuardrailEngine(config=config) as engine:
        decision = engine.validate(text)
    assert decision.output == f"Address: {ADDRESS}, [REDACTED_EMAIL]; DOB: {DOB}. Born on {DOB}."
    assert decision.metadata["checks"]["pii"]["counts"]["found"] == {"address": 1, "email": 1, "dob": 2}
    assert caplog.records
    for value in ("Sample Road", "example.org", "12/09/1999", "2000-01-01"):
        assert value not in caplog.text + str(decision.metadata)


def test_nested_json_and_fenced_fields():
    class Profile(BaseModel):
        rows: list[dict[str, str]]

    data = {"rows": [{"homeAddress": "Flat 4, Demo Towers, Pune", "date_of_birth": "1999-03-12",
                      "ordered": "1999-03-12"}], "d\u200bob": "March 2, 1990"}
    with GuardrailEngine(Profile, config=PolicyConfig(pii_categories=["address", "dob"])) as engine:
        decision = engine.validate(f"```json\n{json.dumps(data)}\n```")
    assert json.loads(decision.output) == {"rows": [
        {"homeAddress": ADDRESS, "date_of_birth": DOB, "ordered": "1999-03-12"}]}
    assert decision.metadata["checks"]["pii"]["counts"]["undeclared"] == {"dob": 1}


def test_no_echo_in_retry():
    class Profile(BaseModel):
        dob: str

        @field_validator("dob")
        @classmethod
        def reject(cls, value):
            raise ValueError(value)

    raw = '{"dob":"1999-02-28"}'
    provider = FakeProvider([raw, raw])
    config = PolicyConfig(pii_categories=["dob"], max_retries=1)
    with GuardrailEngine(Profile, provider=provider, config=config) as engine:
        decision = engine.run("Return a profile.")
    assert decision.action.value == "block" and provider.call_count == 2
    assert "1999-02-28" not in provider.history[1] + str(decision)
    assert "check required fields and value types" in decision.reason


def test_address_preserves_adjacent_fields():
    scanner = PIIScanner(["address", "phone", "pin"])
    result = scanner.check("Home address: 12 Sample Road, Pune PIN: 411001, 9876543210.")
    assert result.transformed_output == f"Home address: {ADDRESS} PIN: [REDACTED_PIN], [REDACTED_PHONE]."

def test_address_continuation_requires_a_postal_line():
    scanner = PIIScanner(["address"])
    text = "Home address:\n12 Demo Road,\nPune, Maharashtra 411001\nOrder 12345"
    assert scanner.check(text).transformed_output == f"Home address:\n{ADDRESS}\nOrder 12345"
    text = "Home address: 12 Demo Road\nOrder ID 12345"
    assert scanner.check(text).transformed_output == f"Home address: {ADDRESS}\nOrder ID 12345"
