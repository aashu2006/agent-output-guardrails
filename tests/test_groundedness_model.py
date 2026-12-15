"""Opt-in real-model tests for GroundednessChecker (MiniLM bi-encoder + DeBERTa NLI).

Marked slow: skipped unless pytest is run with --run-slow.
Also skipped unless the ml extra is installed: pip install -e '.[ml]'
First run downloads the models from HuggingFace.
"""
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from agent_output_guardrails.checks.groundedness import GroundednessChecker

pytestmark = pytest.mark.slow

SOURCE = "The Eiffel Tower was completed in 1889."


@pytest.fixture(scope="module")
def checker():
    return GroundednessChecker()


def test_supported_claim_passes(checker):
    res = checker.check("The Eiffel Tower was completed in 1889.", {"source": SOURCE})
    assert res.error is False
    assert res.passed is True


def test_negated_claim_fails(checker):
    res = checker.check("The Eiffel Tower was not completed in 1889.", {"source": SOURCE})
    assert res.error is False
    assert res.passed is False
    # high cosine, so this was decided by NLI, not rejected by cosine
    assert res.metadata["details"][0]["action"] == "evaluated_by_nli"


def test_wrong_year_claim_fails(checker):
    res = checker.check("The Eiffel Tower was completed in 1898.", {"source": SOURCE})
    assert res.error is False
    assert res.passed is False
    assert res.metadata["details"][0]["action"] == "evaluated_by_nli"


def test_short_refund_answer(checker):
    for answer, expected in [("90 days.", False), ("7 days.", True)]:
        res = checker.check(answer, {"source": "Refunds take 7 days."})
        assert res.metadata["claims_evaluated"] == 1
        assert res.passed is expected, res


def test_cache_is_opt_in_and_rechecks_changed_claims(checker):
    from agent_output_guardrails import GuardrailEngine, PolicyConfig

    assert checker._source_cache is None
    config = PolicyConfig(enabled=["groundedness"], cache_source_embeddings=True)
    with GuardrailEngine(config=config) as engine:
        scanner = engine.groundedness_check
        assert engine.validate(SOURCE, source=SOURCE).action.value == "allow"
        snapshot = scanner._source_cache
        assert isinstance(snapshot[0], bytes) and len(snapshot[0]) == 32
        assert snapshot[1].shape[0] == 1
        wrong = "The Eiffel Tower was completed in 1898."
        assert engine.validate(wrong, source=SOURCE).action.value == "block"
        assert scanner._source_cache is snapshot
        assert engine.validate(wrong, source=wrong).action.value == "allow"
        assert scanner._source_cache[0] != snapshot[0]
        scanner.clear_source_cache()
        assert scanner._source_cache is None
        embed = scanner._get_embedder()
        embed(["A claim."], ["test"] * 129)
        assert scanner._source_cache is None
        embed(["A claim."], ["ab", "c"])
        first = scanner._source_cache[0]
        embed(["A claim."], ["a", "bc"])
        assert scanner._source_cache[0] != first
    assert scanner._source_cache is None
