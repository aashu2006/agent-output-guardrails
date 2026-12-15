"""GeminiProvider with a mocked genai client only: no network, no google-genai needed."""
import logging

import pytest

from agent_output_guardrails.engine import GuardrailEngine
from agent_output_guardrails.config import PolicyConfig
from agent_output_guardrails.policy import Action
from agent_output_guardrails.providers import DEFAULT_GEMINI_MODELS, GeminiProvider, LLMProvider, ProviderError


class FakeAPIError(Exception):
    """Shape of google.genai.errors.APIError: an int .code attribute."""

    def __init__(self, code: int):
        super().__init__(f"{code} error")
        self.code = code


class ReadTimeout(Exception):
    """Same class name as the httpx timeout the SDK raises."""


class _Resp:
    def __init__(self, text):
        self.text = text


class MockClient:
    """client.models.generate_content(model=..., contents=..., config=...) with a script per model."""

    def __init__(self, script: dict[str, list]):
        self.script = {m: list(v) for m, v in script.items()}
        self.calls: list[tuple[str, str, dict]] = []
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls.append((model, contents, config))
        outcome = self.script[model].pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return _Resp(outcome)


def _provider(script, **kw):
    sleeps: list[float] = []
    p = GeminiProvider(
        client=MockClient(script),
        models=kw.pop("models", list(script)),
        sleep=sleeps.append,
        **kw,
    )
    return p, sleeps


def test_is_an_llm_provider_and_returns_text():
    p, _ = _provider({"m1": ["Paris is the capital of France."]})
    assert isinstance(p, LLMProvider)
    assert p.complete("capital of France?") == "Paris is the capital of France."
    assert p.last_model == "m1"


def test_default_model_order_starts_with_flash_lite():
    assert DEFAULT_GEMINI_MODELS[0] == "gemini-3.5-flash-lite"
    assert all("flash" in m for m in DEFAULT_GEMINI_MODELS)


def test_429_falls_back_to_next_model_without_retrying_same_model():
    p, sleeps = _provider({"m1": [FakeAPIError(429)], "m2": ["ok from m2"]})
    assert p.complete("hi") == "ok from m2"
    assert [c[0] for c in p._client.calls] == ["m1", "m2"]
    assert p.last_model == "m2"
    assert sleeps == []


def test_503_retries_same_model_once_then_falls_back():
    p, sleeps = _provider(
        {"m1": [FakeAPIError(503), FakeAPIError(503)], "m2": ["ok"]},
        retries_per_model=1, backoff_s=0.25,
    )
    assert p.complete("hi") == "ok"
    assert [c[0] for c in p._client.calls] == ["m1", "m1", "m2"]
    assert sleeps == [0.25]


def test_503_then_success_on_retry():
    p, sleeps = _provider({"m1": [FakeAPIError(503), "recovered"]}, retries_per_model=1)
    assert p.complete("hi") == "recovered"
    assert len(sleeps) == 1


def test_timeout_is_retried_and_falls_back():
    p, _ = _provider({"m1": [ReadTimeout(), ReadTimeout()], "m2": ["ok"]}, retries_per_model=1)
    assert p.complete("hi") == "ok"


def test_404_model_unavailable_falls_back():
    p, _ = _provider({"gone": [FakeAPIError(404)], "m2": ["ok"]})
    assert p.complete("hi") == "ok"


def test_empty_response_falls_back():
    p, _ = _provider({"m1": [""], "m2": ["answer"]})
    assert p.complete("hi") == "answer"


def test_all_models_failing_raises_provider_error():
    p, _ = _provider({"m1": [FakeAPIError(429)], "m2": [FakeAPIError(503), FakeAPIError(503)]})
    with pytest.raises(ProviderError, match="all Gemini models failed"):
        p.complete("hi")


def test_auth_error_is_not_retried_on_other_models():
    p, _ = _provider({"m1": [FakeAPIError(401)], "m2": ["never"]})
    with pytest.raises(ProviderError, match="401"):
        p.complete("hi")
    assert [c[0] for c in p._client.calls] == ["m1"]


def test_config_defaults_and_kwargs_override():
    p, _ = _provider({"m1": ["a", "b"]}, temperature=0.3, max_output_tokens=200)
    p.complete("x")
    p.complete("x", temperature=0.0, response_mime_type="application/json", system_instruction="Be terse.")
    first, second = p._client.calls[0][2], p._client.calls[1][2]
    assert first == {"temperature": 0.3, "max_output_tokens": 200}
    assert second["temperature"] == 0.0
    assert second["response_mime_type"] == "application/json"
    assert second["system_instruction"] == "Be terse."


def test_logs_and_errors_never_contain_prompt(caplog):
    secret_prompt = "my SSN is 123-45-6789 and my card is 4111111111111111"
    p, _ = _provider({"m1": [FakeAPIError(429)], "m2": [FakeAPIError(500), FakeAPIError(500)]})
    with caplog.at_level(logging.DEBUG, logger="agent_output_guardrails.providers"):
        with pytest.raises(ProviderError) as exc_info:
            p.complete(secret_prompt)
    assert "123-45-6789" not in caplog.text
    assert "4111111111111111" not in caplog.text
    assert "123-45-6789" not in str(exc_info.value)
    assert exc_info.value.__cause__ is None  # SDK exception (may echo request) is not chained
    assert "m1" in caplog.text and "429" in caplog.text


def test_missing_key_raises_clear_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiProvider()


def test_key_is_never_stored_or_shown():
    pytest.importorskip("google.genai")
    key = "AIza-test-key-not-real-0123456789"
    p = GeminiProvider(api_key=key, models=["m1"])  # client construction makes no request
    assert key not in repr(p)
    assert all(key not in repr(v) for k, v in vars(p).items() if k != "_client")


def test_real_sdk_error_class_is_understood():
    errors = pytest.importorskip("google.genai.errors")
    err = errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})
    p, _ = _provider({"m1": [err], "m2": ["ok"]})
    assert p.complete("hi") == "ok"


def test_engine_run_with_gemini_provider_and_provider_failure_blocks():
    p, _ = _provider({"m1": [FakeAPIError(429)]})
    engine = GuardrailEngine(config=PolicyConfig(enabled=["pii"]), provider=p)
    decision = engine.run("hello")
    assert decision.action == Action.BLOCK
    assert "ProviderError" in decision.reason


def test_engine_run_free_text_with_gemini_provider_allows():
    p, _ = _provider({"m1": ["Paris is the capital of France."]})
    engine = GuardrailEngine(config=PolicyConfig(enabled=["pii"]), provider=p)
    decision = engine.run("What is the capital of France?")
    assert decision.action == Action.ALLOW
    assert decision.output == "Paris is the capital of France."
