import json

from pydantic import BaseModel
from agent_output_guardrails.engine import GuardrailEngine
from agent_output_guardrails.checks.toxicity import ToxicityScanner
from agent_output_guardrails.config import PolicyConfig
from agent_output_guardrails.policy import Action


class UserProfile(BaseModel):
    username: str
    bio: str


def test_schema_override_only_applies_to_one_validation():
    class Message(BaseModel):
        text: str

    candidate = '{"text":"demo@example.com"}'
    with GuardrailEngine(UserProfile) as engine:
        result = engine.validate(candidate, schema=Message)
        assert result.action == Action.MODIFY
        assert json.loads(result.output) == {"text": "[REDACTED_EMAIL]"}
        assert engine.validate(candidate).action == Action.BLOCK
        assert engine.validate('{"username":"demo","bio":"hi"}').action == Action.ALLOW


def test_engine_toxicity_blocks_unsafe_output():
    mock_classifier = lambda text: 0.95  # always toxic
    toxic_scanner = ToxicityScanner(threshold=0.8, classifier=mock_classifier)
    config = PolicyConfig(enabled=["schema", "pii", "toxicity"])
    engine = GuardrailEngine(UserProfile, config=config, toxicity_scanner=toxic_scanner)

    candidate = '{"username": "bad_user", "bio": "You stupid idiot"}'
    decision = engine.validate(candidate)

    assert decision.action == Action.BLOCK
    assert "toxic content detected" in decision.reason
    assert "incident_id=" in decision.reason
    assert decision.output is None


def test_engine_toxicity_allows_safe_output():
    mock_classifier = lambda text: 0.05  # safe
    toxic_scanner = ToxicityScanner(threshold=0.8, classifier=mock_classifier)
    config = PolicyConfig(enabled=["schema", "pii", "toxicity"])
    engine = GuardrailEngine(UserProfile, config=config, toxicity_scanner=toxic_scanner)

    candidate = '{"username": "good_user", "bio": "Hello world, have a nice day!"}'
    decision = engine.validate(candidate)

    assert decision.action == Action.ALLOW
    assert decision.reason == "all checks passed"
    assert json.loads(decision.output) == json.loads(candidate)  # validated model JSON ships


def test_engine_skips_toxicity_when_not_in_enabled():
    mock_classifier = lambda text: 1 / 0  # would crash if called
    toxic_scanner = ToxicityScanner(classifier=mock_classifier)
    config = PolicyConfig(enabled=["schema", "pii"])  # toxicity disabled!
    engine = GuardrailEngine(UserProfile, config=config, toxicity_scanner=toxic_scanner)

    candidate = '{"username": "user1", "bio": "Normal bio"}'
    decision = engine.validate(candidate)

    # Must pass without crashing because toxicity was skipped!
    assert decision.action == Action.ALLOW


def test_engine_runs_groundedness_in_parallel():
    from agent_output_guardrails.checks.groundedness import GroundednessChecker

    mock_embed = lambda claims, chunks: [[0.85] * len(chunks) for _ in claims]
    mock_nli = lambda pairs: [0.95 for _ in pairs]  # fully grounded
    grounded_checker = GroundednessChecker(embedder=mock_embed, nli_classifier=mock_nli)

    config = PolicyConfig(enabled=["schema", "pii", "groundedness"])
    engine = GuardrailEngine(UserProfile, config=config, groundedness_checker=grounded_checker)

    candidate = '{"username": "user1", "bio": "Paris is the capital of France."}'
    source = "France has Paris as its capital city."

    decision = engine.validate(candidate, source=source)

    assert decision.action == Action.ALLOW
    assert "parallel" in decision.timings
    assert json.loads(decision.output) == json.loads(candidate)  # validated model JSON ships


def test_engine_blocks_ungrounded_output():
    from agent_output_guardrails.checks.groundedness import GroundednessChecker

    mock_embed = lambda claims, chunks: [[0.10] * len(chunks) for _ in claims]  # below t_low -> ungrounded
    grounded_checker = GroundednessChecker(embedder=mock_embed)

    config = PolicyConfig(enabled=["schema", "groundedness"])
    engine = GuardrailEngine(UserProfile, config=config, groundedness_checker=grounded_checker)

    candidate = '{"username": "user1", "bio": "Aliens landed in Times Square yesterday."}'
    source = "Stock market updates for tech companies."

    decision = engine.validate(candidate, source=source)

    assert decision.action == Action.BLOCK
    assert "cannot verify against source" in decision.reason
    assert decision.output is None


def test_single_check_runs_inline(monkeypatch):
    with GuardrailEngine() as engine:
        def unexpected(*args):
            raise AssertionError("no worker needed for a single check")
        monkeypatch.setattr(engine._workers, "submit", unexpected)
        assert engine.validate("mail me at user@example.com").action == Action.MODIFY


def test_concurrent_requests_stay_isolated_and_close_cleanly():
    from concurrent.futures import ThreadPoolExecutor
    import pytest
    from agent_output_guardrails.providers import FakeProvider

    config = PolicyConfig(enabled=["pii", "toxicity"])
    scanner = ToxicityScanner(classifier=lambda texts: [float("toxic" in t) for t in texts])
    provider = FakeProvider(["unused"])
    with GuardrailEngine(config=config, toxicity_scanner=scanner, provider=provider) as engine:
        inputs = ["ok", "user@example.com", "toxic", "another reply"] * 10
        with ThreadPoolExecutor(max_workers=4) as callers:
            decisions = list(callers.map(engine.validate, inputs))
        assert [d.output for d in decisions] == ["ok", "[REDACTED_EMAIL]", None, "another reply"] * 10
        assert [d.action for d in decisions] == [Action.ALLOW, Action.MODIFY, Action.BLOCK, Action.ALLOW] * 10
    engine.close()
    with pytest.raises(RuntimeError, match="closed"):
        engine.validate("ok")
    with pytest.raises(RuntimeError, match="closed"):
        engine.run("ok")
    assert provider.call_count == 0


def test_single_model_check_uses_worker_pool():
    from threading import current_thread

    threads = []

    def classify(texts):
        threads.append(current_thread())
        return [0.01] * len(texts)

    with GuardrailEngine(config=PolicyConfig(enabled=["toxicity"]),
                         toxicity_scanner=ToxicityScanner(classifier=classify)) as engine:
        assert engine.validate("Hello world.").action == Action.ALLOW
    assert len(threads) == 1 and threads[0] is not current_thread()
