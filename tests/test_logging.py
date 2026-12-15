"""Structured decision logging: one JSON line per decision, never any raw text."""
import json
import logging

import pytest
from pydantic import BaseModel

from agent_output_guardrails.checks.groundedness import GroundednessChecker
from agent_output_guardrails.checks.toxicity import ToxicityScanner
from agent_output_guardrails.config import PolicyConfig
from agent_output_guardrails.engine import GuardrailEngine
from agent_output_guardrails.policy import Action
from agent_output_guardrails.providers import FakeProvider

LOGGER = "agent_output_guardrails.decisions"

EMAIL = "ravi.kumar@example.com"
PHONE = "9876543210"
PROMPT = "SECRET-PROMPT write a profile for Ravi Kumar"
SOURCE = "SECRET-SOURCE Ravi Kumar joined Acme Corp in 2019 as an engineer."
TOXIC = "you worthless moron"
UNGROUNDED = "Ravi Kumar founded Globex Industries on the moon."

# every raw string the engine sees; none of these may appear in any log line
RAW = [EMAIL, PHONE, "SECRET-PROMPT", "SECRET-SOURCE", "Ravi", "Kumar", "worthless",
       "moron", "Globex", "Acme", "not json at all"]


class Profile(BaseModel):
    name: str
    bio: str


def _toxicity():
    return ToxicityScanner(classifier=lambda chunks: [0.99 if "moron" in c else 0.01 for c in chunks])


def _groundedness():
    return GroundednessChecker(
        embedder=lambda claims, chunks: [[0.9] * len(chunks) for _ in claims],
        nli_classifier=lambda pairs: [0.1 if "Globex" in h else 0.95 for _, h in pairs],
    )


def _engine(schema=Profile, log=True, provider=None, max_retries=2):
    return GuardrailEngine(
        schema,
        config=PolicyConfig(enabled=["schema", "pii", "toxicity", "groundedness"],
                            groundedness_on_missing_source="skip" if schema is None else "block",
                            log_decisions=log, max_retries=max_retries),
        toxicity_scanner=_toxicity(),
        groundedness_checker=_groundedness(),
        provider=provider,
    )


def _profile(bio: str) -> str:
    return json.dumps({"name": "Ravi Kumar", "bio": bio})


def _lines(caplog) -> list[dict]:
    return [json.loads(r.getMessage()) for r in caplog.records if r.name == LOGGER]


def _assert_no_raw(caplog):
    text = caplog.text + "".join(
        json.dumps(getattr(r, "guardrail_decision", {})) for r in caplog.records
    )
    for raw in RAW:
        assert raw not in text, f"raw input leaked into log: {raw!r}"


@pytest.fixture
def caplog_info(caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    return caplog


def test_off_by_default(caplog_info):
    _engine(log=False).validate(_profile(f"mail {EMAIL}"), source=SOURCE)
    assert _lines(caplog_info) == []


def test_one_line_per_validate_with_fields(caplog_info):
    _engine().validate(_profile(f"Joined Acme. Mail {EMAIL} or call {PHONE}."), source=SOURCE,
                       request_id="req-1")
    [line] = _lines(caplog_info)
    assert set(line) == {"event", "request_id", "mode", "attempt", "decision",
                         "failed_checks", "reason_codes", "timings_ms"}
    assert line["request_id"] == "req-1"
    assert line["mode"] == "json"
    assert line["decision"] == "modify"
    assert line["reason_codes"] == ["pii_redacted"]
    assert line["failed_checks"] == []
    assert {"schema", "parallel", "policy", "total"} <= set(line["timings_ms"])
    _assert_no_raw(caplog_info)


@pytest.mark.parametrize("candidate, source, action, codes, failed", [
    (_profile(f"{TOXIC}, mail {EMAIL}"), SOURCE, "block", ["toxic"], ["toxicity"]),
    (_profile(UNGROUNDED), SOURCE, "block", ["ungrounded"], ["groundedness"]),
    (_profile("Ravi Kumar joined Acme Corp in 2019."), None, "block", ["missing_source"], ["groundedness"]),
    (f"not json at all {EMAIL} {PHONE}", SOURCE, "block", ["schema_invalid"], ["schema"]),
])
def test_failures_logged_without_raw_text(caplog_info, candidate, source, action, codes, failed):
    _engine().validate(candidate, source=source)
    [line] = _lines(caplog_info)
    assert line["decision"] == action
    assert line["reason_codes"] == codes
    assert line["failed_checks"] == failed
    _assert_no_raw(caplog_info)


def test_toxic_line_carries_incident_id(caplog_info):
    d = _engine().validate(_profile(TOXIC), source=SOURCE)
    [line] = _lines(caplog_info)
    assert line["incident_id"] == d.metadata["incident_id"]


def test_free_text_mode_logged(caplog_info):
    _engine(schema=None).validate(f"Call {PHONE} or mail {EMAIL}.")
    [line] = _lines(caplog_info)
    assert line["mode"] == "text"
    assert line["decision"] == "modify"
    assert line["reason_codes"] == ["groundedness_skipped_no_source", "pii_redacted"]
    _assert_no_raw(caplog_info)


def test_run_logs_every_attempt_with_one_request_id(caplog_info):
    provider = FakeProvider([_profile(UNGROUNDED), _profile(UNGROUNDED),
                             _profile(f"Ravi Kumar joined Acme Corp in 2019. Mail {EMAIL}.")])
    d = _engine(provider=provider).run(PROMPT, source=SOURCE)
    assert d.action == Action.MODIFY

    lines = _lines(caplog_info)
    assert [l["decision"] for l in lines] == ["reask", "reask", "modify"]
    assert [l["attempt"] for l in lines] == [0, 1, 2]
    assert len({l["request_id"] for l in lines}) == 1
    _assert_no_raw(caplog_info)


def test_provider_error_logged(caplog_info):
    class Boom(FakeProvider):
        def complete(self, prompt, **kwargs):
            raise RuntimeError(f"upstream echoed {prompt}")

    d = _engine(provider=Boom([])).run(PROMPT, source=SOURCE, request_id="req-9")
    assert d.action == Action.BLOCK
    assert "provider_error" not in d.metadata  # the returned decision is unchanged
    [line] = _lines(caplog_info)
    assert line["request_id"] == "req-9"
    assert line["reason_codes"] == ["provider_error"]
    _assert_no_raw(caplog_info)


def test_logging_does_not_change_decisions():
    cases = [_profile(f"mail {EMAIL}"), _profile(TOXIC), _profile(UNGROUNDED), "not json"]
    for c in cases:
        on = _engine(log=True).validate(c, source=SOURCE)
        off = _engine(log=False).validate(c, source=SOURCE)
        assert (on.action, on.output) == (off.action, off.output)


def test_empty_and_unverified_never_log_all_passed(caplog_info):
    engine = _engine(schema=None)
    engine.validate("   ")
    engine.validate("Yes.", source=SOURCE)
    empty, unverified = _lines(caplog_info)
    assert empty["reason_codes"] == ["empty_response"]
    assert unverified["reason_codes"] == ["groundedness_unverified"]


def test_request_schema_sets_log_mode_for_one_call(caplog_info):
    with _engine(schema=None) as engine:
        engine.validate(_profile(EMAIL), schema=Profile, source=SOURCE)
        engine.validate(EMAIL)
    assert [line["mode"] for line in _lines(caplog_info)] == ["json", "text"]
    _assert_no_raw(caplog_info)
