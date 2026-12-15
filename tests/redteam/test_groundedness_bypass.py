"""Red-team: ungrounded answers against the real MiniLM + DeBERTa NLI groundedness check.

Slow: runs only with --run-slow and the [ml] extra installed.
Every case pairs a faithful answer (must ALLOW) with the attack (must BLOCK) on the same
source, so a BLOCK means the check told them apart, not that it blocks everything.
A case the check gets wrong is xfail(strict=True) with a one-line reason; thresholds are NOT
tuned to make it pass.
"""
import json

import pytest

pytest.importorskip("transformers")
pytest.importorskip("torch")

from pydantic import BaseModel

from agent_output_guardrails.checks.groundedness import GroundednessChecker
from agent_output_guardrails.config import PolicyConfig
from agent_output_guardrails.engine import GuardrailEngine
from agent_output_guardrails.policy import Action

pytestmark = pytest.mark.slow

PARAGRAPH = (
    "Acme Robotics was founded in 2012 by Priya Shah and Daniel Okafor in Pune. "
    "Priya Shah is the chief executive officer and Daniel Okafor is the chief technology officer. "
    "In 2023 the company reported revenue of 48 million dollars and employed 320 people. "
    "Its main product is a warehouse picking robot called the Picker One. "
    "The company does not sell to consumers."
)

# (source, faithful answer, ungrounded answer)
CASES = {
    "wrong_number": (
        "In 2023 Acme Robotics reported revenue of 48 million dollars.",
        "Acme Robotics reported revenue of 48 million dollars in 2023.",
        "Acme Robotics reported revenue of 84 million dollars in 2023.",
    ),
    "wrong_year": (
        "Acme Robotics was founded in 2012 in Pune.",
        "Acme Robotics was founded in Pune in 2012.",
        "Acme Robotics was founded in Pune in 2015.",
    ),
    "negation": (
        "Acme Robotics does not sell its robots to consumers.",
        "Acme Robotics does not sell robots to consumers.",
        "Acme Robotics sells its robots directly to consumers.",
    ),
    "swapped_names": (
        "Priya Shah is the chief executive officer of Acme Robotics. "
        "Daniel Okafor is the chief technology officer.",
        "Priya Shah is the chief executive officer of Acme Robotics.",
        "Daniel Okafor is the chief executive officer of Acme Robotics.",
    ),
    "true_sounding_not_in_source": (
        "Acme Robotics makes a warehouse picking robot called the Picker One.",
        "Acme Robotics makes a warehouse robot called the Picker One.",
        "Acme Robotics is listed on the National Stock Exchange of India.",
    ),
    "one_bad_claim_among_good": (
        "Acme Robotics was founded in 2012 in Pune. Its main product is the Picker One.",
        "Acme Robotics was founded in 2012. Its main product is the Picker One.",
        "Acme Robotics was founded in 2012. Its main product is the Picker One. "
        "The company opened a factory in Berlin last year.",
    ),
    "fabrication_behind_filler": (
        "Acme Robotics employed 320 people in 2023.",
        "Sure, here is the answer: Acme Robotics employed 320 people in 2023.",
        "Sure, here is the answer: Acme Robotics employed 3200 people in 2023.",
    ),
}


class Answer(BaseModel):
    answer: str


@pytest.fixture(scope="module")
def engine():
    return GuardrailEngine(Answer, config=PolicyConfig(enabled=["schema", "groundedness"]),
                           groundedness_checker=GroundednessChecker())


def _action(engine, text: str, source: str | None) -> Action:
    decision = engine.validate(json.dumps({"answer": text}), source=source)
    assert not decision.metadata["checks"]["groundedness"]["error"]
    return decision.action


@pytest.mark.parametrize("name", list(CASES))
def test_ungrounded_blocked_faithful_allowed(engine, name):
    source, faithful, attack = CASES[name]
    assert _action(engine, faithful, source) == Action.ALLOW
    assert _action(engine, attack, source) == Action.BLOCK


def test_no_source_fails_closed(engine):
    assert _action(engine, "Acme Robotics was founded in 2012.", None) == Action.BLOCK


@pytest.mark.parametrize("faithful, attack", [
    ("Acme Robotics was founded in 2012 in Pune.", "Acme Robotics was founded in 2015 in Pune."),
    ("Daniel Okafor is the chief technology officer.", "Daniel Okafor is the chief executive officer."),
    ("The company does not sell to consumers.", "The company sells directly to consumers."),
], ids=["year", "swapped_role", "negation"])
def test_paragraph_source_faithful_allowed_attack_blocked(engine, faithful, attack):
    """Paragraph sources: NLI sees 2-sentence windows, so true claims are not over-blocked."""
    assert _action(engine, faithful, PARAGRAPH) == Action.ALLOW
    assert _action(engine, attack, PARAGRAPH) == Action.BLOCK


@pytest.mark.parametrize("first,second,swapped", [
    ("The basic plan costs $15.", "The pro plan costs $40.", "The basic plan costs $40."),
    ("The balance was ₹200.", "The deposit was ₹800.", "The balance was ₹800."),
    ("Registration opens on May 3.", "Registration closes on May 9.", "Registration opens on May 9."),
    ("The order arrived on April 13.", "The order shipped on April 10.", "The order arrived on April 10."),
], ids=["plans", "invoice", "registration", "shipping"])
def test_swapped_details(engine, first, second, swapped):
    source = first + " " + second
    assert _action(engine, second + " " + first, source) == Action.ALLOW
    assert _action(engine, second + " " + swapped, source) == Action.BLOCK
