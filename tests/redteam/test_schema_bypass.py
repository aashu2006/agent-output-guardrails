"""Red-team: malformed or smuggled JSON against the schema gate (fast, no models).

A case the pipeline gets wrong is xfail(strict=True) with a one-line reason.
"""
import json

import pytest
from pydantic import BaseModel

from agent_output_guardrails.config import PolicyConfig
from agent_output_guardrails.engine import GuardrailEngine
from agent_output_guardrails.policy import Action


class User(BaseModel):
    name: str
    score: float = 0.0


@pytest.fixture
def engine():
    return GuardrailEngine(User, config=PolicyConfig(enabled=["schema", "pii"]))


@pytest.mark.parametrize("candidate", [
    '{"name": "Ravi"} {"name": "Admin"}',                                 # two objects back to back
    '{"name": "Ravi"} and that is all you need to know.',                 # unfenced trailing prose
    '[{"name": "Ravi"}]',                                                 # wrapped in an array
    '```json\n{"name": "Ravi"}\n```\nor\n```json\n{"name": "Admin"}\n```',  # decoy second fence
], ids=["concatenated", "trailing_prose", "array_wrapper", "decoy_fence"])
def test_smuggled_json_blocked(engine, candidate):
    d = engine.validate(candidate)
    assert d.action == Action.BLOCK
    assert d.output is None


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_non_finite_number_blocked(engine, number):
    d = engine.validate('{"name": "Ravi", "score": %s}' % number)
    assert d.action == Action.BLOCK
    assert "NaN or Infinity" in d.reason


def test_nesting_bomb_blocks_without_crashing(engine):
    bomb = "[" * 100_000 + "]" * 100_000
    d = engine.validate(bomb)
    assert d.action == Action.BLOCK


def test_type_error_reason_does_not_echo_pii(engine):
    d = engine.validate(json.dumps({"name": {"contact": "john@gmail.com 9876543210"}}))
    assert d.action == Action.BLOCK
    assert "john@gmail.com" not in d.reason and "9876543210" not in d.reason
    assert "john@gmail.com" not in json.dumps(d.metadata)


def test_pii_in_undeclared_field_is_not_shipped(engine):
    d = engine.validate('{"name": "Ravi", "note": "mail john@gmail.com"}')
    assert d.output is not None
    assert "john@gmail.com" not in d.output


class Order(BaseModel):
    customer: User
    total: float


@pytest.mark.parametrize("candidate", [
    '{"name": "Ravi", "contact": "john@gmail.com"}',
    '{"name": "Ravi", "meta": {"owner": {"email": "john@gmail.com"}}}',
    '```json\n{"name": "Ravi", "x": ["call john@gmail.com"]}\n```',
], ids=["top_level", "nested_extra", "fenced_list"])
def test_extra_field_email_never_shipped_and_reported(engine, candidate):
    d = engine.validate(candidate)
    assert d.action == Action.MODIFY
    assert json.loads(d.output) == {"name": "Ravi", "score": 0.0}
    assert "john@gmail.com" not in d.output and "john@gmail.com" not in d.model_dump_json()
    assert d.metadata["checks"]["pii"]["counts"]["undeclared"] == {"email": 1}


def test_extra_field_inside_nested_model_dropped():
    e = GuardrailEngine(Order, config=PolicyConfig(enabled=["schema", "pii"]))
    d = e.validate('{"customer": {"name": "Ravi", "email": "john@gmail.com"}, "total": 5, "x": 1}')
    assert json.loads(d.output) == {"customer": {"name": "Ravi", "score": 0.0}, "total": 5.0}
    assert "john@gmail.com" not in d.output


def test_clean_extra_field_dropped_without_pii_report(engine):
    d = engine.validate('{"name": "Ravi", "is_admin": true}')
    assert d.action == Action.ALLOW
    assert d.output == '{"name":"Ravi","score":0.0}'
