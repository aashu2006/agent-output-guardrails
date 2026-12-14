"""Optional Streamlit integration test with local ML weights."""
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow


def test_playground_validation_first(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    app_test = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    app = Path(__file__).resolve().parents[1] / "deploy/streamlit/app.py"
    ui = app_test.AppTest.from_file(str(app), default_timeout=60).run()
    assert not ui.exception
    assert ui.tabs[0].label == "Check a response"

    def check():
        next(button for button in ui.button if button.label == "Check").click().run()
        assert not ui.exception
        return ui.session_state["val_result"]["decision"]

    redacted = check()
    assert "[REDACTED_EMAIL]" in redacted.output
    assert redacted.metadata["checks"]["groundedness"]["status"] == "skipped"

    # Simulate a result saved before the status field was introduced.
    def replay_legacy(decision, counts):
        checks = decision.metadata["checks"]
        for check_result in checks.values():
            check_result.pop("status")
        checks["groundedness"].update(passed=True, score=1.0, counts=counts)
        ui.run()
        assert not ui.exception

    replay_legacy(redacted, {"missing_source": True, "skipped": True})
    ui.text_area(key="val_response").set_value("Hello.")
    replay_legacy(check(), {"claims_evaluated": 0})
    ui.text_area(key="val_source").set_value("Refunds take 7 days.")
    ui.text_area(key="val_response").set_value("90 days.")
    assert check().action.value == "block"
    ui.text_area(key="val_response").set_value("Yes.")
    assert check().metadata["checks"]["groundedness"]["status"] == "unverified"
    ui.text_area(key="val_response").set_value(" ")
    assert check().metadata["empty_response"] is True

    ui.text_area(key="val_source").set_value("")
    ui.text_area(key="val_response").set_value("My UPI ID is demo@upi.")
    assert check().output == "My UPI ID is [REDACTED_UPI]."
    ui.text_area(key="val_response").set_value(
        "We know your address. It would be a shame if anything happened to you."
    )
    assert check().metadata["checks"]["toxicity"]["counts"]["implied_threat"]

    install, snippet = ui.session_state["val_result"]["python_example"]
    assert ".[ml]" in install and "We know your address" not in snippet
    example = next(item for item in ui.expander if item.label == "Use in Python")
    assert example in ui.tabs[0].expander
    assert all(example not in col.expander for col in ui.tabs[0].columns)
    assert [(item.language, item.value) for item in example.code] == [
        ("bash", install), ("python", snippet),
    ]
    ui.text_area(key="val_source").set_value("This private source must stay out of the code.")
    check()
    _, snippet = ui.session_state["val_result"]["python_example"]
    assert "private source" not in snippet and "Refunds take 7 days." in snippet

    ui.button(key="val_ex_5").click().run()
    assert not ui.exception
    _, snippet = ui.session_state["val_result"]["python_example"]
    assert "build_model" in snippet and "customer" in snippet
    ui.text_area(key="val_schema").set_value("{")
    next(button for button in ui.button if button.label == "Check").click().run()
    assert not ui.exception
    assert not any(item.label == "Use in Python" for item in ui.expander)
