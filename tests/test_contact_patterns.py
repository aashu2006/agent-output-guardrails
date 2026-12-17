import json

import pytest
from pydantic import BaseModel

from agent_output_guardrails import Action, GuardrailEngine, PIIScanner, PolicyConfig


@pytest.mark.parametrize("category,label,value", [
    ("employee_id", "Employee ID: ", "EMP-9042"),
    ("employee_id", "emp_id=", "AZ_23"),
    ("employee_id", "Staff number # ", "004321"),
    ("employee_id", "Employee No. ", "9876543210"),
    ("customer_id", "Customer ID is ", "CUST-44B"),
    ("customer_id", "clientId: ", "C-4\u200b2"),
    ("customer_id", "Cust number: ", "00123456789"),
])
def test_ids(category, label, value):
    scanner = PIIScanner([*PolicyConfig().pii_categories, category])
    result = scanner.check(f"{label}{value}. Order 123 is ready.")
    assert result.transformed_output == f"{label}[REDACTED_{category.upper()}]. Order 123 is ready."
    assert result.metadata == {"found": {category: 1}}


@pytest.mark.parametrize("text", [
    "customer ID is missing", "Employee ID: unknown", "Employee ID: 2026-12-17",
    "Reference ID: EMP-0421", "Order number: 123456", "Customer satisfaction: 95",
    "customer_id: alex123@example.com", "Employee ID: A1", "customer ID: " + "x" * 64 + "2",
])
def test_id_controls(text):
    assert PIIScanner(["customer_id", "employee_id"]).check(text).transformed_output is None


def test_ids_nested_numeric_and_string_fields():
    data = {"rows": [{"customerId": "C-001", "employee_id": 4012, "orderId": "X-040"}]}
    assert PIIScanner().check(json.dumps(data)).transformed_output is None
    scanner = PIIScanner(["customer_id", "employee_id"])
    result = scanner.check(json.dumps(data), {"parsed": data})
    assert json.loads(result.transformed_output)["rows"] == [{
        "customerId": "[REDACTED_CUSTOMER_ID]", "employee_id": "[REDACTED_EMPLOYEE_ID]", "orderId": "X-040",
    }]
    assert result.metadata == {"found": {"customer_id": 1, "employee_id": 1}}


def test_numeric_schema_blocks_after_id_replacement():
    class Record(BaseModel):
        employee_id: int

    with GuardrailEngine(Record, config=PolicyConfig(pii_categories=["employee_id"])) as engine:
        decision = engine.validate('{"employee_id": 4012}')
    assert decision.action == Action.BLOCK and decision.output is None


@pytest.mark.parametrize("value", [
    "+1 (202) 555-0134", "+44 20 7946 0958", "+33 1 23 45 67 89", "+81312345678",
    "+61 2 5550 1234", "+49-30-12345678", "+971\u00a050\u00a0123\u00a04567", "+1.202.555.0134",
    "+44 7\u200b700 900123", "+91 98765 43210",
])
def test_whole_international_numbers(value):
    result = PIIScanner().check(f"Call {value}.")
    assert result.transformed_output == "Call [REDACTED_PHONE]."
    assert result.metadata == {"found": {"phone": 1}}


@pytest.mark.parametrize("value", [
    "::", "::1", "2001:db8::a", "2001:0db8:0000:0000:0000:ff00:0042:8329",
    "fe80::abcd", "::ffff:192.0.2.128", "2001:db8:0:1::2",
])
def test_ipv6(value):
    result = PIIScanner().check(f"Host {value}. URL https://[{value}]:8443/a")
    assert result.transformed_output == "Host [REDACTED_IP]. URL https://[[REDACTED_IP]]:8443/a"
    assert result.metadata == {"found": {"ip": 2}}


@pytest.mark.parametrize("value", [
    "10:20:30", "aa:bb:cc:dd:ee:ff", "2001:db8:::1", "1:2:3:4:5:6:7:8:9", "name::method",
    "user@localhost", "upitest@internal", "add +1234", "Order 12345 67890", "v1.2.3.4.5.6",
])
def test_contact_controls(value):
    assert PIIScanner().check(value).transformed_output is None


def test_upi_and_email_do_not_overlap():
    text = "Pay 9876543210@kotak or VPA: test.user@newbank. Email: test.user@kotak.example."
    result = PIIScanner().check(text)
    assert result.transformed_output == "Pay [REDACTED_UPI] or VPA: [REDACTED_UPI]. Email: [REDACTED_EMAIL]."
    assert result.metadata == {"found": {"upi": 2, "email": 1}}


def test_upi_custom_handle_requires_context():
    data = {"upi_id": "demo@newbank", "other": "demo@newbank", "vpa": "demo@newbank.example"}
    scanner = PIIScanner(["upi"])
    result = scanner.check(json.dumps(data), {"parsed": data})
    assert json.loads(result.transformed_output) == {**data, "upi_id": "[REDACTED_UPI]"}
    assert scanner.check("UPI: demo@newbank.example").transformed_output is None


def test_new_matches_still_respect_category_selection():
    assert PIIScanner(["email"]).check("EMP ID: 4012, UPI: alice@demo, ::1, +44 20 7946 0958").transformed_output is None
