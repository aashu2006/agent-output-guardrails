"""Free-text mode: GuardrailEngine(schema=None). No schema gate, checks run on plain text."""
from pydantic import BaseModel

from agent_output_guardrails.checks.groundedness import GroundednessChecker
from agent_output_guardrails.checks.toxicity import ToxicityScanner
from agent_output_guardrails.config import PolicyConfig
from agent_output_guardrails.engine import GuardrailEngine
from agent_output_guardrails.policy import Action
from agent_output_guardrails.providers import FakeProvider

SOURCE = "Acme Corp was founded in 2012 by Sarah Jenkins. The invoice of $4,999 is due December 31."
GROUNDED = "Acme Corp was founded in 2012 by Sarah Jenkins."
HALLUCINATED = "Acme Corp was acquired by Google for ten billion dollars."

ALL = ["pii", "toxicity", "groundedness"]


def _toxicity(score_fn=None):
    # keyword mock: "idiot" is toxic, everything else clean
    fn = score_fn or (lambda texts: [0.97 if "idiot" in t.lower() else 0.02 for t in texts])
    return ToxicityScanner(threshold=0.8, classifier=fn)


def _grounded_mock():
    """Embedder: everything is similar. NLI: entailed only when the claim mentions 2012/Jenkins."""
    embed = lambda claims, chunks: [[0.9] * len(chunks) for _ in claims]
    nli = lambda pairs: [0.95 if ("2012" in h or "Jenkins" in h) else 0.05 for _, h in pairs]
    return GroundednessChecker(embedder=embed, nli_classifier=nli, on_missing_source="skip")


def _engine(enabled=ALL, provider=None, groundedness=None, max_retries=2, toxicity=None):
    return GuardrailEngine(
        config=PolicyConfig(enabled=enabled, max_retries=max_retries, groundedness_on_missing_source="skip"),
        toxicity_scanner=toxicity or _toxicity(),
        groundedness_checker=groundedness or _grounded_mock(),
        provider=provider,
    )


# --- validate() ---------------------------------------------------------------

def test_clean_text_allow():
    d = _engine().validate("Paris is the capital of France.")
    assert d.action == Action.ALLOW
    assert d.output == "Paris is the capital of France."
    assert "schema" not in d.metadata["checks"]
    assert "schema" not in d.timings and "parallel" in d.timings


def test_pii_text_modify_ships_redacted_text():
    text = "Contact Priya at priya.sharma@example.com or +91 9876543210 for details."
    d = _engine().validate(text)
    assert d.action == Action.MODIFY
    assert d.output == "Contact Priya at [REDACTED_EMAIL] or [REDACTED_PHONE] for details."
    assert d.metadata["checks"]["pii"]["counts"]["found"] == {"email": 1, "phone": 1}


def test_toxic_text_block():
    d = _engine().validate("You are an idiot and nobody likes you.")
    assert d.action == Action.BLOCK
    assert "toxic content detected" in d.reason
    assert d.output is None


def test_toxic_text_with_retries_left_still_blocks_never_reasks():
    d = _engine().validate("You idiot.", retries_left=2)
    assert d.action == Action.BLOCK


def test_hallucination_with_source_blocks_when_no_retries():
    d = _engine().validate(HALLUCINATED, source=SOURCE)
    assert d.action == Action.BLOCK
    assert "cannot verify against source" in d.reason
    assert d.output is None


def test_hallucination_with_source_reasks_when_retries_left():
    d = _engine().validate(HALLUCINATED, source=SOURCE, retries_left=1)
    assert d.action == Action.REASK
    assert "groundedness" in d.reason


def test_grounded_text_with_source_allows():
    d = _engine().validate(GROUNDED, source=SOURCE)
    assert d.action == Action.ALLOW
    assert d.metadata["checks"]["groundedness"]["passed"] is True


def test_groundedness_skipped_without_source_and_models_never_called():
    def boom(*_):
        raise AssertionError("groundedness model must not run without a source")
    checker = GroundednessChecker(embedder=boom, nli_classifier=boom, on_missing_source="skip")
    d = _engine(groundedness=checker).validate("Paris is the capital of France.")
    assert d.action == Action.ALLOW
    g = d.metadata["checks"]["groundedness"]
    assert g["passed"] is None and g["status"] == "skipped"
    assert g["counts"]["missing_source"] and "score" not in g
    assert "skipped" in d.reason


def test_source_via_context_dict():
    d = _engine().validate(HALLUCINATED, context={"source": SOURCE})
    assert d.action == Action.BLOCK


def test_json_text_is_not_parsed_in_free_text_mode():
    d = _engine(enabled=["pii"]).validate('{"a": 1')  # broken JSON is just text here
    assert d.action == Action.ALLOW
    assert d.output == '{"a": 1'


def test_empty_text_blocks_before_inference():
    for text in ("", "  \t\n"):
        d = _engine().validate(text)
        assert d.action == Action.BLOCK and d.output is None
        assert d.metadata == {"empty_response": True, "checks": {}}


def test_check_crash_fails_closed():
    def crash(_):
        raise RuntimeError("model died")
    d = _engine(toxicity=ToxicityScanner(classifier=crash)).validate("hello there friend")
    assert d.action == Action.BLOCK
    assert "internal error in toxicity" in d.reason


# --- run() --------------------------------------------------------------------

def test_run_reasks_on_hallucination_and_sends_source():
    provider = FakeProvider([HALLUCINATED, GROUNDED])
    d = _engine(provider=provider).run("Who founded Acme?", source=SOURCE)
    assert d.action == Action.ALLOW
    assert d.output == GROUNDED
    assert d.metadata["attempts"] == 1
    assert provider.call_count == 2
    repair = provider.history[1]
    assert "[REFERENCE CONTEXT]" in repair and "Sarah Jenkins" in repair
    assert "[VALIDATION FEEDBACK]" in repair
    assert "plain-text response" in repair
    assert "required schema" not in repair


def test_run_hallucinates_every_time_then_blocks():
    provider = FakeProvider([HALLUCINATED] * 3)
    d = _engine(provider=provider, max_retries=2).run("Who founded Acme?", source=SOURCE)
    assert d.action == Action.BLOCK
    assert d.metadata["attempts"] == 2
    assert provider.call_count == 3


def test_run_toxic_blocks_without_reask():
    provider = FakeProvider(["You idiot.", GROUNDED])
    d = _engine(provider=provider).run("Say something", source=SOURCE)
    assert d.action == Action.BLOCK
    assert provider.call_count == 1


def test_run_pii_modifies_without_reask():
    provider = FakeProvider(["Email me at a.b@example.com please.", "unused"])
    d = _engine(provider=provider).run("contact?")
    assert d.action == Action.MODIFY
    assert d.output == "Email me at [REDACTED_EMAIL] please."
    assert provider.call_count == 1


def test_run_clean_without_source_allows():
    provider = FakeProvider(["The capital of France is Paris."])
    d = _engine(provider=provider).run("What is the capital of France?")
    assert d.action == Action.ALLOW
    assert d.output == "The capital of France is Paris."


def test_repair_prompt_never_contains_raw_pii_in_free_text():
    hallucinated_with_pii = "Acme was bought by Google, call 9876543210 now."
    provider = FakeProvider([hallucinated_with_pii, GROUNDED])
    d = _engine(provider=provider).run("Who founded Acme?", source=SOURCE)
    assert d.action == Action.ALLOW
    assert "9876543210" not in provider.history[1]
    # bracket headers in untrusted text are neutralized, so the marker arrives as (REDACTED_PHONE)
    assert "(REDACTED_PHONE)" in provider.history[1]


# --- JSON mode is unchanged ----------------------------------------------------

class Item(BaseModel):
    name: str


def test_json_mode_still_requires_valid_json():
    engine = GuardrailEngine(Item, config=PolicyConfig(enabled=["schema", "pii"]))
    assert not engine.free_text
    assert engine.validate("plain text").action == Action.BLOCK
    assert engine.validate('{"name": "x"}').action == Action.ALLOW


def test_json_mode_repair_prompt_wording_unchanged():
    provider = FakeProvider(['{"name": 1}', '{"name": "ok"}'])
    engine = GuardrailEngine(Item, config=PolicyConfig(enabled=["schema"]), provider=provider)
    assert engine.run("give json").action == Action.ALLOW
    assert "strictly adhering to the required schema" in provider.history[1]


def test_missing_source_default_blocks_even_with_retries():
    d = GuardrailEngine(config=PolicyConfig(enabled=["groundedness"])).validate("90 days.", retries_left=2)
    assert d.action == Action.BLOCK
    assert d.metadata["checks"]["groundedness"]["status"] == "unverified"


def test_short_number_is_checked_even_in_mixed_answer():
    d = _engine().validate(GROUNDED + " 90 days.", source=SOURCE)
    assert d.action == Action.BLOCK
    assert d.metadata["checks"]["groundedness"]["counts"]["claims_evaluated"] == 2


def test_no_claims_block_without_perfect_score():
    d = _engine().validate("Yes.", source=SOURCE)
    assert d.action == Action.BLOCK
    g = d.metadata["checks"]["groundedness"]
    assert g["status"] == "unverified" and "score" not in g
