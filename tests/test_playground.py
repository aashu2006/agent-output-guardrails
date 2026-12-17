"""Optional Streamlit integration test with local ML weights."""
import html
from importlib.util import find_spec
import json
import re
import shlex
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow
NAMES = find_spec("en_core_web_sm") is not None


def test_playground_validation_first(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    app_test = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app = Path(__file__).resolve().parents[1] / "deploy/streamlit/app.py"
    ui = app_test.AppTest.from_file(str(app), default_timeout=60).run()
    assert not ui.exception
    assert [tab.label for tab in ui.tabs] == [
        "Check a response", "Ask a model", "Retry demo", "How it works",
    ]
    # AppTest bypasses hit-testing. Guard the desktop controls' stacking above the title.
    markup = "\n".join(item.value for item in ui.markdown)
    assert re.search(r"\.st-key-theme_bar\s*\{[^}]*z-index:\s*[1-9]\d*\s*;", markup)
    assert 'href="https://github.com/aashu2006/agent-output-guardrails"' in markup

    assert 'href="https://pypi.org/project/agent-output-guardrails/"' in markup
    for label in ("GitHub", "PyPI"):
        assert f'aria-label="{label}"><svg aria-hidden="true"' in markup
        assert f"</svg><span>{label}</span>" in markup
    for mode in ("light", "dark"):
        assert f"@media (prefers-color-scheme: {mode})" in markup
        assert f".st-key-theme_bar .st-key-theme_{mode} {{ display: none;" in markup
    assert "calc(3 * var(--tap-width) + 6px)" in markup
    assert "#ffc91d" in markup and "#3775a9" in markup
    assert [item.value for item in ui.tabs[0].code] == ["python -m pip install agent-output-guardrails"]

    def result_text():
        return " ".join(item.value for item in ui.tabs[0].markdown)

    def check():
        next(button for button in ui.button if button.label == "Check").click().run()
        assert not ui.exception
        return ui.session_state["val_result"]["decision"]

    assert "What gets checked" in result_text()
    assert "JSON shape" not in result_text()
    assert "Offline demo" not in result_text()
    assert any("Offline demo" in item.value for item in ui.tabs[1].markdown)
    ui.radio(key="val_mode").set_value("JSON").run()
    assert "JSON shape" in result_text()
    ui.radio(key="val_mode").set_value("Free text").run()
    assert ui.session_state["val_examples"] is True
    assert [button.label for button in ui.tabs[0].expander[0].button] == [
        "Plain answer", "Email and phone", "Toxic answer", "Secrets", "Made-up facts", "Broken JSON",
    ]
    redacted = check()
    assert "What gets checked" not in result_text()
    assert all(item.value != "python -m pip install agent-output-guardrails" for item in ui.tabs[0].code)
    assert ui.session_state["val_examples"] is False
    assert "[REDACTED_EMAIL]" in redacted.output
    assert redacted.metadata["checks"]["groundedness"]["status"] == "skipped"

    assert ("[PERSON_NAME]" in redacted.output) == NAMES
    assert ("Names use an English model." if NAMES else "Names off.") in result_text()
    assert ("3 removed" if NAMES else "2 removed") in result_text() and "No source given" in result_text()
    assert "JSON shape" not in result_text()
    assert "elapsed" in result_text() and "Timings" not in result_text()

    assert "labelled bank accounts and secrets" in result_text()
    assert "Use sample data only." in result_text()

    # Simulate a result saved before the status field was introduced.
    def replay_legacy(decision, counts):
        checks = decision.metadata["checks"]
        for check_result in checks.values():
            check_result.pop("status")
        checks["groundedness"].update(passed=True, score=1.0, counts=counts)
        ui.run()
        assert not ui.exception

    replay_legacy(redacted, {"missing_source": True, "skipped": True})
    ui.text_area(key="val_response").set_value("API_KEY=synthetic_example")
    assert check().output == "API_KEY=[REDACTED_API_KEY]"
    ui.text_area(key="val_response").set_value("Hello.")
    replay_legacy(check(), {"claims_evaluated": 0})
    ui.text_area(key="val_source").set_value("Refunds take 7 days.")
    ui.text_area(key="val_response").set_value("90 days.")
    assert check().action.value == "block"
    assert "Revise or remove unsupported claims" in result_text()
    assert "Show your fallback" in result_text()
    assert all(item.value != "Nothing. Blocked." for item in ui.tabs[0].code)
    ui.text_area(key="val_response").set_value("Yes.")
    assert check().metadata["checks"]["groundedness"]["status"] == "unverified"
    assert "Try a complete factual sentence" in result_text()
    ui.text_area(key="val_response").set_value(" ")
    assert check().metadata["empty_response"] is True

    ui.text_area(key="val_source").set_value("")
    ui.text_area(key="val_response").set_value("My UPI ID is demo@upi.")
    assert check().output == "My UPI ID is [REDACTED_UPI]."
    ui.text_area(key="val_response").set_value(
        "We know your address. It would be a shame if anything happened to you."
    )
    assert check().metadata["checks"]["toxicity"]["counts"]["implied_threat"]

    assert "Remove it and check again" in result_text()
    install, snippet = ui.session_state["val_result"]["python_example"]
    assert "bank_account" in snippet and ("person_name" in snippet) == NAMES
    assert 'python -m pip install "agent-output-guardrails[ml' in install
    assert '>=2.2.0"' in install and "We know your address" not in snippet
    assert "address" in snippet and "dob" in snippet
    example = next(item for item in ui.expander if item.label == "Use in your app")
    assert example in ui.tabs[0].expander
    assert all(example not in col.expander for col in ui.tabs[0].columns)
    assert [tab.label for tab in example.tabs] == ["Python", "API", "cURL"]
    assert [(item.language, item.value) for item in example.tabs[0].code] == [
        ("bash", install), ("python", snippet),
    ]

    def http_payload():
        panel = next(item for item in ui.expander if item.label == "Use in your app")
        _, api, curl = panel.tabs
        setup, endpoint, body = (item.value for item in api.code)
        assert setup == curl.code[0].value
        assert setup.splitlines()[0] == 'python -m pip install "agent-output-guardrails[api]"'
        assert "repo root" not in " ".join(item.value for item in panel.markdown)
        assert endpoint == "POST http://127.0.0.1:8000/v1/validate"
        args = shlex.split(curl.code[1].value.replace("\\\n", ""))
        assert args == ["curl", "-sS", endpoint.split()[1], "-H",
                        "Content-Type: application/json", "--data-raw", body]
        return json.loads(body)

    assert http_payload() == {"candidate": "Email me at alex@example.com"}
    ui.text_area(key="val_source").set_value("This private source must stay out of the code.")
    check()
    _, snippet = ui.session_state["val_result"]["python_example"]
    assert "private source" not in snippet and "Refunds take 7 days." in snippet

    assert http_payload() == {"candidate": "Email me at alex@example.com"}
    ui.text_area(key="val_source").set_value("")

    def check_text(text):
        ui.text_area(key="val_response").set_value(text)
        return check().output

    assert check_text("Home address: Flat 4B, Sample Heights, Pune 411001.") == (
        "Home address: [REDACTED_ADDRESS]."
    )
    assert check_text("DOB: 29 February 2000. Order date: 2025-03-14.") == (
        "DOB: [REDACTED_DOB]. Order date: 2025-03-14."
    )
    assert check_text("Customer ID: CUST-4402. Employee ID: EMP-1702.") == (
        "Customer ID: [REDACTED_CUSTOMER_ID]. Employee ID: [REDACTED_EMPLOYEE_ID]."
    )
    assert check_text("Call +44 20 7946 0958. Host: 2001:db8::1. VPA: demo@newbank.") == (
        "Call [REDACTED_PHONE]. Host: [REDACTED_IP]. VPA: [REDACTED_UPI]."
    )
    assert check_text("Bank account number: 12345678901.") == "Bank account number: [REDACTED_BANK_ACCOUNT]."
    subject = "[PERSON_NAME]" if NAMES else "Mohan Sharma"
    assert check_text("Mohan Sharma spent 20$ on Saridon.") == f"{subject} spent 20$ on Saridon."
    ui.button(key="val_ex_3").click().run()
    assert ui.session_state["val_result"]["decision"].output == (
        "Order 7341 is ready. Your OTP is [REDACTED_OTP]. API_KEY=[REDACTED_API_KEY]"
    )
    ui.button(key="val_ex_5").click().run()
    assert not ui.exception
    payload = http_payload()
    assert payload["schema"] == {"message": "str"}
    assert json.loads(payload["candidate"]) == {"message": "Email me at alex@example.com"}
    _, snippet = ui.session_state["val_result"]["python_example"]
    assert "build_model" in snippet and "customer" in snippet
    assert ui.session_state["val_examples"] is False
    assert "Invalid JSON near character 43" in result_text()
    assert "Use double quotes" in result_text() and "Timings" in result_text()
    assert "not run" in result_text()

    ui.text_area(key="val_response").set_value('{"customer":"demo@example.com"}')
    assert check().action.value == "block"
    assert "1 found" in result_text() and "1 removed" not in result_text()
    assert "demo@example.com" not in result_text()
    assert check().action.value == "block"
    assert "Check required fields and value types" in result_text()

    ui.text_area(key="val_response").set_value(
        '{"customer":"Demo","amount":1,"paid":true,"extra":"demo@example.com"}'
    )
    assert check().action.value == "modify"
    assert "fields outside the schema" in result_text()
    assert "1 removed" in result_text() and "demo@example.com" not in result_text()

    ui.radio(key="val_mode").set_value("Free text").run()
    assert not ui.exception
    assert "val_result" not in ui.session_state
    assert not any(item.label == "Use in your app" for item in ui.expander)

    ui.button(key="val_ex_5").click().run()
    ui.text_area(key="val_schema").set_value("{")
    next(button for button in ui.button if button.label == "Check").click().run()
    assert not ui.exception
    assert not any(item.label == "Use in your app" for item in ui.expander)


@pytest.mark.parametrize("embedded", [False, True])
def test_mobile_toolbar_clearance(monkeypatch, embedded):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    app_test = pytest.importorskip("streamlit.testing.v1")
    from streamlit import context

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(type(context), "is_embedded", property(lambda _: embedded), raising=False)
    app = Path(__file__).resolve().parents[1] / "deploy/streamlit/app.py"
    ui = app_test.AppTest.from_file(str(app), default_timeout=60).run()
    assert not ui.exception
    markup = "\n".join(item.value for item in ui.markdown)
    assert ("height: calc(100% - var(--cloud-top) - var(--cloud-bottom))" in markup) == (not embedded)


def test_retry_highlight_tracks_the_selected_demo(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    app_test = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app = Path(__file__).resolve().parents[1] / "deploy/streamlit/app.py"
    ui = app_test.AppTest.from_file(str(app), default_timeout=60).run()

    def highlighted():
        assert not ui.exception
        return [name for name in ("fixed", "broken")
                if ui.button(key=f"retry_{name}").proto.type == "primary"]

    assert highlighted() == []
    for name, action, attempts in [("broken", "block", 3), ("fixed", "allow", 2), ("broken", "block", 3)]:
        ui.button(key=f"retry_{name}").click().run()
        assert highlighted() == [name]
        result = ui.session_state["reask_result"]
        assert result["final"].action.value == action
        assert len(result["attempts"]) == attempts

    ui.button(key="theme_dark").click().run()
    assert ui.session_state["theme"] == "dark"
    assert not any("prefers-color-scheme:" in item.value for item in ui.markdown)
    assert any(".st-key-theme_bar .st-key-theme_dark { display: none;" in item.value
               for item in ui.markdown)
    assert highlighted() == ["broken"]
    ui.button(key="theme_light").click().run()
    assert ui.session_state["theme"] == "light"
    assert highlighted() == ["broken"]


def test_unavailable_source_check_is_visible_but_not_offered(monkeypatch):
    pytest.importorskip("torch")
    st = pytest.importorskip("streamlit")
    app_test = pytest.importorskip("streamlit.testing.v1")
    from agent_output_guardrails.checks.groundedness import GroundednessChecker

    def unavailable(self):
        raise RuntimeError("offline test")

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(GroundednessChecker, "_get_embedder", unavailable)
    app = Path(__file__).resolve().parents[1] / "deploy/streamlit/app.py"
    st.cache_resource.clear()
    try:
        ui = app_test.AppTest.from_file(str(app), default_timeout=60).run()
        assert not ui.exception
        assert ui.text_area(key="val_source").disabled
        assert any("Source check unavailable" in item.value for item in ui.markdown)
        assert not any("Add a source" in item.value for item in ui.tabs[0].markdown)
        ui.button(key="val_ex_4").click().run()
        assert not ui.exception
        assert "groundedness" not in ui.session_state["val_result"]["decision"].metadata["checks"]
        assert any("Its model didn't load" in html.unescape(item.value) for item in ui.tabs[0].markdown)
    finally:
        st.cache_resource.clear()


def test_offline_examples_and_text_header(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    app_test = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app = Path(__file__).resolve().parents[1] / "deploy/streamlit/app.py"
    ui = app_test.AppTest.from_file(str(app), default_timeout=60).run()
    assert not ui.exception
    assert any(item.value == '<h1 class="g-title">agent output guardrails</h1>' for item in ui.markdown)
    assert not ui.tabs[1].text_area
    how = " ".join(item.value for item in ui.tabs[3].markdown)
    assert "runs once" in how and "up to 2 retries" in how
    assert "Without a source" in how
    assert ui.session_state["offline_menu"]
    supported = "modify" if NAMES else "allow"
    for i, (action, attempts) in enumerate([
        ("allow", 1), ("modify", 1), (supported, 1), (supported, 2), ("block", 3), ("allow", 1),
    ]):
        ui.button(key=f"offline_{i}").click().run()
        assert not ui.exception
        assert not ui.session_state["offline_menu"]
        assert ui.button(key=f"offline_{i}").proto.type == "primary"
        result = ui.session_state["offline_result"]
        assert result["final"].action.value == action
        assert len(result["attempts"]) == attempts
        assert result["free_text"] == (i != 5)
    ui.button(key="theme_dark").click().run()
    assert ui.session_state["offline_index"] == 5
    assert ui.session_state["offline_result"]["final"].action.value == "allow"


def test_live_prompt_controls_with_fake_client(monkeypatch):
    pytest.importorskip("torch")
    st = pytest.importorskip("streamlit")
    app_test = pytest.importorskip("streamlit.testing.v1")
    from agent_output_guardrails.providers import GeminiProvider

    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-test-key")
    monkeypatch.setattr(GeminiProvider, "make_client", staticmethod(lambda *args, **kwargs: object()))
    monkeypatch.setattr(GeminiProvider, "complete", lambda *args, **kwargs: "Paris is the capital of France.")
    app = Path(__file__).resolve().parents[1] / "deploy/streamlit/app.py"
    st.cache_resource.clear()
    try:
        ui = app_test.AppTest.from_file(str(app), default_timeout=60).run()
        assert not ui.exception
        assert ui.text_area(key="ask_prompt").value
        next(button for button in ui.button if button.label == "Ask").click().run()
        assert not ui.exception
        assert ui.session_state["ask_result"]["final"].action.value == "allow"
        monkeypatch.setattr(GeminiProvider, "complete", lambda *args, **kwargs: "password: synthetic-only")
        ui.session_state["last_ask_click"] = 0
        next(button for button in ui.button if button.label == "Ask").click().run()
        assert not ui.exception
        result = ui.session_state["ask_result"]
        assert result["final"].output == "password: [REDACTED_PASSWORD]"
        assert "synthetic-only" not in str(result["attempts"])
        ui.button(key="ask_ex_5").click().run()
        assert not ui.exception
        assert "ask_result" not in ui.session_state
        assert ui.text_area(key="ask_schema").value
    finally:
        st.cache_resource.clear()


def test_same_policy_across_playground_api_and_sdk(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    app_test = pytest.importorskip("streamlit.testing.v1")
    from fastapi.testclient import TestClient
    from agent_output_guardrails.api import create_app
    from agent_output_guardrails.engine import GuardrailEngine, _reason_codes

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GUARDRAILS_WARMUP", raising=False)
    # Capture the policy actually used by the playground, including optional PII.
    policies = []
    validate = GuardrailEngine.validate

    def capture(engine, *args, **kwargs):
        policies.append(engine.config)
        return validate(engine, *args, **kwargs)

    app = Path(__file__).resolve().parents[1] / "deploy/streamlit/app.py"
    ui = app_test.AppTest.from_file(str(app), default_timeout=120).run()
    assert not ui.exception

    def check(text, source):
        ui.text_area(key="val_response").set_value(text)
        ui.text_area(key="val_source").set_value(source or "")
        next(b for b in ui.button if b.label == "Check").click().run()
        assert not ui.exception
        return ui.session_state["val_result"]["decision"]

    with monkeypatch.context() as patch:
        patch.setattr(GuardrailEngine, "validate", capture)
        check("Thanks.", None)
    policy = policies[-1]
    assert set(policy.enabled) == {"schema", "pii", "toxicity", "groundedness"}
    with GuardrailEngine(config=policy) as sdk, TestClient(create_app(policy)) as client:
        for text, source, action in [
            ("Thanks.", None, "allow"),
            ("DOB: 2000-02-29.", None, "modify"),
            ("Customer ID: 98765 43210.", None, "modify"),
            ("Returns take 5 days.", "Returns take 15 days.", "block"),
        ]:
            ui_result = check(text, source)
            decision = sdk.validate(text, source=source)
            response = client.post("/v1/validate", json={"candidate": text, "source": source})
            assert response.status_code == 200
            data = response.json()
            assert data["action"] == decision.action.value == ui_result.action.value == action
            assert data["output"] == decision.output == ui_result.output
            assert data["reason_codes"] == _reason_codes(decision) == _reason_codes(ui_result)
            assert data["checks"] == decision.metadata["checks"] == ui_result.metadata["checks"]
