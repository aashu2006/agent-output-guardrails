import asyncio
import json
import logging
from threading import Barrier, get_ident

import pytest
from pydantic import BaseModel, field_validator

from agent_output_guardrails import Action, FakeProvider, GuardrailEngine, PolicyConfig, ValidationItem


class Reply(BaseModel):
    message: str


def test_batch_keeps_order_and_mixed_modes():
    items = ["hello", ValidationItem('{"message":"demo@example.org"}', schema=Reply), "", "ok"]
    with GuardrailEngine(check_workers=1) as engine:
        decisions = engine.validate_batch(items, concurrency=2)
        assert [d.action for d in decisions] == [Action.ALLOW, Action.MODIFY, Action.BLOCK, Action.ALLOW]
        assert [d.output for d in decisions] == ["hello", '{"message":"[REDACTED_EMAIL]"}', None, "ok"]
        assert engine.validate_batch([]) == []
        assert "demo@example.org" not in repr(items[1])
    with pytest.raises(RuntimeError):
        engine.validate_batch(["closed"])


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_invalid_batch_concurrency(limit):
    with GuardrailEngine() as engine, pytest.raises(ValueError):
        engine.validate_batch(["hello"], concurrency=limit)


@pytest.mark.parametrize("items", ["one reply", [None], ["valid", ValidationItem(2)], [ValidationItem("", schema=str)]])
def test_bad_batch_rejected_before_scheduling(items):
    with GuardrailEngine() as engine, pytest.raises(TypeError):
        engine.validate_batch(items)


def test_async_uses_background_threads_and_isolates_failures():
    loop_thread = get_ident()
    barrier = Barrier(2)

    def detect(text):
        assert get_ident() != loop_thread
        if text == "first":
            return []
        barrier.wait(timeout=4)
        if text == "broken":
            raise RuntimeError("candidate leaked")
        return [(0, len(text))]

    async def run():
        config = PolicyConfig(pii_categories=["person_name"])
        async with GuardrailEngine(config=config, name_detector=detect, check_workers=1) as engine:
            assert (await engine.avalidate("first")).action == Action.ALLOW
            decisions = await engine.avalidate_batch(["demo", "broken"], concurrency=2)
            assert decisions[0].output == "[PERSON_NAME]"
            assert decisions[1].reason_codes == ["pii_error"]
            assert decisions[1].output is None and "candidate leaked" not in str(decisions[1])

    asyncio.run(run())


def test_async_run_uses_the_same_retry_budget():
    provider = FakeProvider(["bad", "still bad", '{"message":"ok"}'])
    with GuardrailEngine(Reply, PolicyConfig(max_retries=1), provider=provider) as engine:
        decision = asyncio.run(engine.arun("return json"))
        assert decision.action == Action.BLOCK
        assert provider.call_count == 2 and decision.metadata["attempts"] == 1


def test_batch_separates_sources():
    from agent_output_guardrails import GroundednessChecker

    checker = GroundednessChecker(embedder=lambda claims, chunks: [[1.] * len(chunks) for _ in claims],
                                  nli_classifier=lambda pairs: [1.] * len(pairs))
    text = "Returns take five days."
    with GuardrailEngine(config=PolicyConfig(enabled=["groundedness"]),
                         groundedness_checker=checker) as engine:
        a, b = engine.validate_batch([ValidationItem(text, source=text), text])
    assert a.action == Action.ALLOW
    assert b.reason_codes == ["missing_source"]


def test_custom_patterns_yaml_and_overlap(tmp_path):
    policy = tmp_path / "policy.yml"
    policy.write_text("custom_patterns: ['CASE-[0-9]{4}', 'ID: demo', 'ABCD', 'CDEF']\n")
    with GuardrailEngine.from_yaml(policy) as engine:
        d = engine.validate("ID: demo@example.org CASE-0\u200b123 ABCDEF")
        assert d.output == "[REDACTED_CUSTOM] [REDACTED_CUSTOM] [REDACTED_CUSTOM]"
        assert d.metadata["checks"]["pii"]["counts"]["found"] == {"custom": 3}


def test_custom_json_values_keys_and_collision():
    class Data(BaseModel):
        data: dict[str, tuple[str, ...]]

    with GuardrailEngine(Data, PolicyConfig(custom_patterns=[r"CASE-\d+"])) as engine:
        d = engine.validate(r'{"data":{"CASE-1":["CASE-\u0032"]}}')
        assert json.loads(d.output) == {"data": {"[REDACTED_CUSTOM]": ["[REDACTED_CUSTOM]"]}}
        collision = engine.validate('{"data":{"CASE-1":[],"CASE-2":[]}}')
        assert collision.reason_codes == ["pii_error"] and collision.output is None


def test_custom_pattern_cannot_break_schema_or_log_all_passed(caplog):
    class Numeric(BaseModel):
        ticket: int

    config = PolicyConfig(log_decisions=True, custom_patterns=["98765"])
    with GuardrailEngine(Numeric, config) as engine, caplog.at_level(logging.INFO):
        d = engine.validate('{"ticket":98765}', request_id="user@example.org")
    assert d.action == Action.BLOCK and d.output is None
    assert d.reason_codes == ["redaction_invalid"]
    assert "all_passed" not in caplog.text and "redaction_invalid" in caplog.text
    assert "user@example.org" not in caplog.text and "98765" not in caplog.text


@pytest.mark.parametrize("pattern", ["", "(", ".*", "a" * 1025])
def test_reject_invalid_or_unbounded_empty_matches(pattern):
    with pytest.raises(ValueError):
        GuardrailEngine(config=PolicyConfig(custom_patterns=[pattern]))


def test_custom_patterns_cannot_silently_be_disabled():
    with pytest.raises(ValueError):
        GuardrailEngine(config=PolicyConfig(enabled=["toxicity"], custom_patterns=["x"]))


def test_custom_runtime_errors_block():
    class Slow:
        def finditer(self, text, *, overlapped, timeout):
            assert timeout > 0
            raise TimeoutError(text)

    with GuardrailEngine(config=PolicyConfig(custom_patterns=["(?=private)"])) as engine:
        assert engine.validate("private").reason_codes == ["pii_error"]
        engine.pii_check.patterns = (Slow(),)
        d = engine.validate("private")
        assert d.reason_codes == ["pii_error"] and d.output is None and "private" not in str(d)


def test_schema_messages_and_custom_ids_stay_out_of_retries(caplog):
    class Sensitive(BaseModel):
        message: str

        @field_validator("message")
        @classmethod
        def check(cls, value):
            if "CASE-" in value:
                raise ValueError(value)
            return value

    provider = FakeProvider(['{"message":"CASE-123"}', '{"message":"ok"}'])
    policy = PolicyConfig(custom_patterns=["CASE-[0-9]+"], log_decisions=True)
    with GuardrailEngine(Sensitive, policy, provider=provider) as engine, caplog.at_level(logging.INFO):
        d = engine.run("return json", request_id="private@example.org")
        assert d.action == Action.ALLOW
    assert "CASE-123" not in provider.history[1] + caplog.text
    lines = [r.guardrail_decision for r in caplog.records if hasattr(r, "guardrail_decision")]
    assert len(lines) == 2 and lines[0]["request_id"] == lines[1]["request_id"]
    assert "private@example.org" not in caplog.text


def test_default_schema_errors_hide_dynamic_keys_and_validator_messages():
    class Data(BaseModel):
        data: dict[str, int]

    with GuardrailEngine(Data) as engine:
        d = engine.validate('{"data":{"secret@example.com":"bad"}}')
        assert d.action == Action.BLOCK and "secret@example.com" not in str(d)


def test_cancelled_provider_cannot_trigger_another_attempt():
    from threading import Event

    entered, release = Event(), Event()

    class Waiting(FakeProvider):
        def complete(self, prompt, **kwargs):
            entered.set()
            assert release.wait(timeout=5)
            return super().complete(prompt, **kwargs)

    provider = Waiting(["bad", "bad"])

    async def run():
        async with GuardrailEngine(Reply, provider=provider) as engine:
            task = asyncio.create_task(engine.arun("test"))
            assert await asyncio.to_thread(entered.wait, 4)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            release.set()

    asyncio.run(run())
    assert provider.call_count == 1


def test_escaped_data_not_echoed_to_repair_provider():
    provider = FakeProvider([r'{"wrong":"demo\u0040example.org"}', '{"message":"fine"}'])
    with GuardrailEngine(Reply, provider=provider) as engine:
        assert engine.run("return json").action == Action.ALLOW
    assert "example.org" not in provider.history[1]


def test_patterns_are_optional_and_require_a_matcher(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "regex", None)
    with GuardrailEngine() as engine:
        assert engine.validate("example").action == Action.ALLOW
    with pytest.raises(ImportError, match="patterns"):
        GuardrailEngine(config=PolicyConfig(custom_patterns=["private"]))


def test_default_policy_does_not_copy_validator_messages_to_decision():
    class Echo(BaseModel):
        message: str

        @field_validator("message")
        @classmethod
        def echo(cls, value):
            raise ValueError(value)

    with GuardrailEngine(Echo) as engine:
        decision = engine.validate('{"message":"private@example.org"}')
    assert decision.reason_codes == ["schema_invalid"]
    assert "private@example.org" not in str(decision)


def test_batch_limits_active_callers_and_keeps_opaque_ids(caplog):
    from threading import Lock

    batch_gate = Barrier(2)
    lock = Lock()
    active = peak = 0

    def detect(text):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(active, peak)
        batch_gate.wait(timeout=5)
        with lock:
            active -= 1
        return []

    config = PolicyConfig(pii_categories=["person_name"], log_decisions=True)
    rows = [ValidationItem(str(i), request_id=f"req-{i}") for i in range(6)]
    with GuardrailEngine(config=config, name_detector=detect) as engine, caplog.at_level(logging.INFO):
        results = engine.validate_batch(rows, concurrency=2)
    assert peak == 2
    assert [d.output for d in results] == [row.candidate for row in rows]
    assert {r.guardrail_decision["request_id"] for r in caplog.records if hasattr(r, "guardrail_decision")} == {
        row.request_id for row in rows
    }
