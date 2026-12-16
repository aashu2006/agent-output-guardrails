import csv
import json
import sys
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest

from deploy.streamlit import playground_feedback as feedback


def test_local_feedback(tmp_path, monkeypatch):
    path = tmp_path / "test.csv"
    monkeypatch.setattr(feedback, "LOCAL_FILE", path)
    with path.open("w", newline="") as file:
        csv.writer(file).writerow(feedback.HEADER)
    with pytest.raises(ValueError):
        feedback.save_feedback(None, None, "", "", None, "")
    feedback.save_feedback(None, "Good", "", "", None, "")
    feedback.save_feedback(None, "Mixed", " =1+1", "A, B", "Maybe", "@example")
    with path.open(newline="") as file:
        header, first, second = csv.reader(file)
    assert header == list(feedback.HEADER)
    assert first[1:] == ["Good", "", "", "", ""]
    assert second[1:] == ["Mixed", "'=1+1", "A, B", "Maybe", "'@example"]


def test_apps_script(monkeypatch):
    config = {"url": "https://script.google.com/macros/s/test/exec", "secret": "a" * 32}
    send = Mock(side_effect=[BytesIO(b'{"ok":true}'), BytesIO(b'{"ok":false}'), BytesIO(b'<html>')])
    monkeypatch.setattr(feedback, "urlopen", send)
    feedback.save_feedback(config, "Poor", "comment", "", "No", "")
    request = send.call_args.args[0]
    assert request.full_url == config["url"]
    assert json.loads(request.data) == {"secret": config["secret"], "answers": ["Poor", "comment", "", "No", ""]}
    for _ in range(2):
        with pytest.raises(ValueError):
            feedback.save_feedback(config, "Good", "", "", None, "")
    for invalid in ({"secret": ""}, {"url": "https://example.org/exec"}):
        with pytest.raises(ValueError):
            feedback.save_feedback(config | invalid, "Good", "", "", None, "")
    assert send.call_count == 3


@pytest.mark.slow
def test_feedback_form(monkeypatch, tmp_path):
    app_test = pytest.importorskip("streamlit.testing.v1")
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "playground_feedback", feedback)
    monkeypatch.setattr(feedback, "LOCAL_FILE", tmp_path / "feedback.csv")
    app = Path(__file__).resolve().parents[1] / "deploy/streamlit/app.py"
    ui = app_test.AppTest.from_file(str(app), default_timeout=60)
    ui.secrets["feedback"] = {"url": "fake"}
    writer = Mock(side_effect=[RuntimeError("private error"), None])
    monkeypatch.setattr(feedback, "save_feedback", writer)
    ui.run()
    assert not ui.exception

    def submit():
        next(b for b in ui.button if b.label == "Send feedback").click().run()
        assert not ui.exception

    submit()
    assert ui.warning and not writer.called
    ui.radio(key="fb_rating").set_value("Mixed")
    ui.radio(key="fb_interest").set_value("Maybe")
    ui.text_area(key="fb_comments").set_value("Helpful")
    ui.text_input(key="fb_requests").set_value("More examples")
    submit()
    assert ui.error and "private error" not in ui.error[0].value
    assert ui.text_area(key="fb_comments").value == "Helpful"
    submit()
    assert writer.call_args.args[1:] == ("Mixed", "Helpful", "More examples", "Maybe", "")
    ui.run()
    assert writer.call_count == 2
    assert not any(b.label == "Send feedback" for b in ui.button)
