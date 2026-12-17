"""Local API contract, using FastAPI's in-process client."""
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from agent_output_guardrails.api import create_app
from agent_output_guardrails.config import PolicyConfig


@pytest.fixture(autouse=True)
def disable_server_warmup(monkeypatch):
    # An exported server setting must not load real models before test doubles are installed.
    monkeypatch.delenv("GUARDRAILS_WARMUP", raising=False)


@pytest.fixture
def client():
    app = create_app(PolicyConfig())
    with TestClient(app) as c:
        yield c
    with pytest.raises(RuntimeError, match="closed"):
        app.state.engine.validate("after shutdown")


def test_api_docs_and_health(client):
    assert client.get("/").url.path == "/docs"
    assert "/v1/validate" in client.get("/openapi.json").json()["paths"]
    assert client.get("/health").json() == {"status": "ok", "enabled": ["schema", "pii"]}


@pytest.mark.parametrize("candidate, action, output, code", [
    ("Hello", "allow", "Hello", "all_passed"),
    ("Email me at alex@example.com", "modify", "Email me at [REDACTED_EMAIL]", "pii_redacted"),
    ("   ", "block", None, "empty_response"),
])
def test_text(client, candidate, action, output, code):
    response = client.post("/v1/validate", json={"candidate": candidate})
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    data = response.json()
    assert data["action"] == action and data["output"] == output
    assert data["reason_codes"] == [code]
    assert data["timings_ms"]["total"] >= 0
    assert "alex@example.com" not in response.text


def test_json_schema_redaction_and_block(client):
    spec = {"schema": {"message": "str"}}
    data = client.post("/v1/validate", json={
        **spec, "candidate": '{"message":"demo@upi","extra":"private"}'
    }).json()
    assert data["action"] == "modify"
    assert json.loads(data["output"]) == {"message": "[REDACTED_UPI]"}
    assert data["checks"]["schema"]["status"] == "passed"
    for candidate in ('{"wrong":"private"}', '{"message":"private","message":"more"}', "private"):
        response = client.post("/v1/validate", json={**spec, "candidate": candidate})
        assert response.status_code == 200 and "private" not in response.text
        assert response.json()["action"] == "block" and response.json()["output"] is None
        assert response.json()["reason_codes"] == ["schema_invalid"]


@pytest.mark.parametrize("payload", [
    {}, {"candidate": 123}, {"candidate": "private" * 1200},
    {"candidate": "private", "schema": {"key": "private"}},
    {"candidate": "private", "schema": {"type": "object", "properties": {"id": {"type": {}}}}},
    {"candidate": "private", "source": "private source"},
    {"candidate": "private", "enabled": []},
])
def test_invalid_input_is_private(client, payload):
    response = client.post("/v1/validate", json=payload)
    assert response.status_code == 422 and "private" not in response.text


def test_malformed_request_is_private(client):
    response = client.post("/v1/validate", content='{"candidate":"private",',
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 422 and "private" not in response.text


def test_json_and_text_share_server_workers(monkeypatch):
    app = create_app(PolicyConfig(enabled=["schema", "pii", "toxicity"]))
    with TestClient(app) as client:
        engine = app.state.engine
        monkeypatch.setattr(engine.toxicity_check, "_classifier", lambda text: 0.01)
        submissions = []
        submit = engine._workers.submit

        def track(fn, *args):
            submissions.append(fn)
            return submit(fn, *args)

        monkeypatch.setattr(engine._workers, "submit", track)
        body = {"schema": {"message": "str"}, "candidate": '{"message":"hello"}'}
        for payload in [body, {"candidate": "hello"}, body]:
            assert client.post("/v1/validate", json=payload).json()["action"] == "allow"
        assert submissions == [engine.toxicity_check.check] * 3
        assert engine.free_text


def test_concurrent_schemas_do_not_cross_requests(client):
    def validate(i):
        key = f"field{i}"
        candidate = {key: i}
        body = {"schema": {key: "int"}, "candidate": json.dumps(candidate)}
        return json.loads(client.post("/v1/validate", json=body).json()["output"])
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(validate, range(12))) == [{f"field{i}": i} for i in range(12)]


def test_server_policy_and_checker_failure(monkeypatch, tmp_path):
    path = tmp_path / "policy.yaml"
    path.write_text("enabled: [pii, groundedness]\n")
    monkeypatch.setenv("GUARDRAILS_CONFIG", str(path))
    app = create_app()
    with TestClient(app) as client:
        body = {"candidate": "A private answer is here."}
        result = client.post("/v1/validate", json=body).json()
        assert result["reason_codes"] == ["missing_source"]
        scanner = app.state.engine.groundedness_check
        scanner._embedder = lambda *args: 1 / 0
        for fields in [body, {"candidate": json.dumps(body), "schema": {"candidate": "str"}}]:
            response = client.post("/v1/validate", json={**fields, "source": "private source"})
            assert "private" not in response.text
            assert response.json()["reason_codes"] == ["groundedness_error"]
            assert response.json()["output"] is None


def test_api_benchmark_uses_json_endpoint(monkeypatch, capsys):
    from benchmarks import latency_bench

    calls = []
    post = TestClient.post

    def record(client, url, **kwargs):
        calls.append((url, "schema" in kwargs["json"]))
        return post(client, url, **kwargs)

    monkeypatch.setattr(TestClient, "post", record)
    monkeypatch.setattr("sys.argv", ["bench", "--core-only", "--api", "--requests", "4",
                                    "--workers", "2", "--target-p95", "10000"])
    latency_bench.main()
    assert calls == [("/v1/validate", True)] * (len(latency_bench.SYNTHETIC_PAYLOADS) + 4)
    report = capsys.readouterr().out
    assert "in-process JSON API" in report and "Requests Evaluated: 4" in report
    assert "API startup (ms)" in report
    assert "test@example.com" not in report


def test_model_warmup_is_opt_in_and_skips_disabled_models(monkeypatch, caplog):
    from agent_output_guardrails.checks.toxicity import ToxicityScanner
    from agent_output_guardrails.checks.groundedness import GroundednessChecker

    calls = []

    def classify(texts):
        calls.append("toxicity")
        return [0.01] * len(texts)

    def entail(pairs):
        calls.append("nli")
        return [0.99] * len(pairs)

    monkeypatch.setattr(ToxicityScanner, "_get_classifier", lambda self: classify)
    monkeypatch.setattr(GroundednessChecker, "_get_embedder", lambda self: lambda a, b: [[1.0]])
    monkeypatch.setattr(GroundednessChecker, "_get_nli", lambda self: entail)
    caplog.set_level("INFO", logger="agent_output_guardrails.decisions")
    policy = PolicyConfig(enabled=["toxicity", "groundedness"], log_decisions=True)
    with TestClient(create_app(policy)):
        assert not calls
    monkeypatch.setenv("GUARDRAILS_WARMUP", "1")
    with TestClient(create_app(PolicyConfig())):
        assert not calls
    with TestClient(create_app(policy)):
        assert sorted(calls) == ["nli", "toxicity"]
    assert not any(r.name == "agent_output_guardrails.decisions" for r in caplog.records)


@pytest.mark.parametrize("similarity, message", [(0.0, "did not reach NLI"), (None, "failed for groundedness")])
def test_failed_warmup_stops_startup(monkeypatch, similarity, message):
    from agent_output_guardrails.checks.groundedness import GroundednessChecker

    monkeypatch.setenv("GUARDRAILS_WARMUP", "1")
    monkeypatch.setattr(GroundednessChecker, "_get_embedder", lambda self: lambda a, b: [[similarity]])
    with pytest.raises(RuntimeError, match=message):
        with TestClient(create_app(PolicyConfig(enabled=["groundedness"]))):
            pytest.fail("API started without the configured model")


def test_engine_factory_uses_app_policy_and_closes():
    from agent_output_guardrails.engine import GuardrailEngine

    config = PolicyConfig(enabled=["pii"], pii_categories=["person_name"])

    def factory(config):
        return GuardrailEngine(config=config, name_detector=lambda _: [(0, 4)])

    app = create_app(config, engine_factory=factory)
    with TestClient(app) as client:
        assert app.state.engine.config is config
        result = client.post("/v1/validate", json={"candidate": "Demo called."})
        assert result.json()["output"] == "[PERSON_NAME] called."
    with pytest.raises(RuntimeError, match="closed"):
        app.state.engine.validate("Demo called.")


def test_server_only_custom_patterns_and_redaction_failure():
    with TestClient(create_app(PolicyConfig(custom_patterns=[r"CASE-\d+", r"\b81234\b"]))) as c:
        response = c.post("/v1/validate", json={"candidate": "Ticket CASE-42"})
        assert response.json()["output"] == "Ticket [REDACTED_CUSTOM]"
        assert "CASE-42" not in response.text
        blocked = c.post("/v1/validate", json={"candidate": '{"code":81234}', "schema": {"code": "int"}})
        assert blocked.json()["reason_codes"] == ["redaction_invalid"]
        assert blocked.json()["output"] is None and "81234" not in blocked.text
        rejected = c.post("/v1/validate", json={"candidate": "CASE-42", "custom_patterns": ["CASE"]})
        assert rejected.status_code == 422 and "CASE" not in rejected.text
