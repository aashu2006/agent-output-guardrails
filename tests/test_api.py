"""Local API contract, using FastAPI's in-process client."""
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from guardrails.api import create_app
from guardrails.config import PolicyConfig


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
