"""Opt-in real-model tests for GroundednessChecker (MiniLM bi-encoder + DeBERTa NLI).

Marked slow: skipped unless pytest is run with --run-slow.
Also skipped unless the ml extra is installed: pip install -e '.[ml]'
First run downloads the models from HuggingFace.
"""
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from guardrails.checks.groundedness import GroundednessChecker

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
