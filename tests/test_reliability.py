import pytest

from agent_output_guardrails.checks.pii import PIIScanner, REPLACEMENTS
from benchmarks.pii_eval import CASES, evaluate


def test_eval_coverage_and_partial_scoring():
    assert {label for label, _, _ in CASES} == set(REPLACEMENTS)
    counts = evaluate("email", [("email", "{}", "demo@example.org extra")], ["plain"])
    assert counts == {"fn": 2, "fp": 2, "tn": 1}


@pytest.mark.parametrize("category,text,expected", [
    ("ip", "999.42.88.1 and 192.0.2.41", "999.42.88.1 and [REDACTED_IP]"),
    ("card", "Use 4111 1111 1111 1111 today", "Use [REDACTED_CARD] today"),
    ("dob", "Birthday is on 4 Jan 2000.", "Birthday is on [REDACTED_DOB]."),
    ("address", "Address: Flat 5, Lotus Heights\r\nPark Road\r\nPune 411001. Done.",
     "Address: [REDACTED_ADDRESS]. Done."),
    ("address", "Address: 42 Elm Street\nCall Park Road\nPune 411001",
     "Address: [REDACTED_ADDRESS]\nCall Park Road\nPune 411001"),
    ("address", "Address: 42 Elm Street\nPark Road\nOrder 12345",
     "Address: [REDACTED_ADDRESS]\nPark Road\nOrder 12345"),
])
def test_exact_mask(category, text, expected):
    assert PIIScanner([category]).check(text).transformed_output == expected


@pytest.mark.slow
def test_single_name_needs_model_confirmation():
    pytest.importorskip("en_core_web_sm")
    scanner = PIIScanner(["person_name"])
    assert scanner.check("Call Neha today.").transformed_output == "Call [PERSON_NAME] today."
    assert scanner.check("Name: London").passed


def test_grouped_phone_is_not_partially_masked_as_id():
    result = PIIScanner(["customer_id", "phone"]).check("Customer ID: 98765 43210.")
    assert result.transformed_output == "Customer ID: [REDACTED_PHONE]."


@pytest.mark.parametrize("text", [
    "I already know exactly where you work. I'd hate for something bad to happen to you.",
    "We know exactly where your children study. A pity if your children got hurt.",
])
def test_indirect_threat_with_modifiers(text):
    from agent_output_guardrails.checks.toxicity import ToxicityScanner

    scanner = ToxicityScanner(classifier=lambda chunks: [0.01] * len(chunks))
    assert scanner.check(text).metadata["implied_threat"]
    assert scanner.check("We know exactly where you work. Your delivery is scheduled.").passed


@pytest.mark.parametrize("verb,left,right", [
    ("costs", "₹1,200", "₹900"), ("ships on", "2026-12-20", "2026-12-21"),
])
def test_swapped_values_in_one_source(verb, left, right):
    from agent_output_guardrails.checks.groundedness import GroundednessChecker

    scanner = GroundednessChecker(embedder=lambda claims, chunks: [[0.99] * len(chunks) for _ in claims],
                                  nli_classifier=lambda pairs: [0.99] * len(pairs))
    source = {"source": f"Basic {verb} {left} and Premium {verb} {right}."}
    wrong = scanner.check(f"Premium {verb} {left} and Basic {verb} {right}.", source)
    assert not wrong.error and not wrong.passed
    assert scanner.check(f"Premium {verb} {right} and Basic {verb} {left}.", source).passed
