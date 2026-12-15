"""Execute snippets built from synthetic fixtures only."""
import json
import runpy

import pytest

from deploy.streamlit.python_example import python_example
from guardrails import Action, PolicyConfig


def test_quickstart(capsys):
    runpy.run_module("examples.quickstart", run_name="__main__")
    assert capsys.readouterr().out.splitlines() == [
        "Your refund is on the way.",
        "Email [REDACTED_EMAIL] for help.",
        "Answer unavailable.",
    ]


def test_core_example_runs_without_ml(capsys):
    install, code = python_example(PolicyConfig(), None, False)
    assert install == "python -m pip install ."
    assert "schema" not in code and "source" not in code
    exec(code, {})
    assert capsys.readouterr().out.strip() == "Email me at [REDACTED_EMAIL]"


@pytest.mark.parametrize("spec", [
    {"order": {"amount": "int", "items": ["str"]}, "customer": "str?"},
    {"type": "object", "properties": {"note": {"enum": ["it's a quote\nnext line"]}}},
])
def test_json_examples_round_trip(spec):
    install, code = python_example(PolicyConfig(), json.dumps(spec), False)
    namespace = {}
    exec(code, namespace)
    assert namespace["decision"].action == Action.ALLOW
    assert json.loads(namespace["decision"].output) == json.loads(namespace["answer"])


def test_configuration_matches_available_checks():
    config = PolicyConfig(enabled=["schema", "pii", "toxicity"], toxicity_threshold=0.72,
                          groundedness_on_missing_source="skip", pii_categories=["phone"])
    install, code = python_example(config, None, True)
    assert ".[ml]" in install
    assert "groundedness" not in code and "source" not in code
    assert "toxicity_threshold=0.72" in code and "pii_categories=['phone']" in code
    compile(code, "<example>", "exec")


@pytest.mark.slow
def test_groundedness_example_falls_back_when_blocked(capsys):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    config = PolicyConfig(enabled=["pii", "groundedness"], groundedness_on_missing_source="skip")
    install, code = python_example(config, None, True)
    assert ".[ml]" in install
    namespace = {}
    exec(code, namespace)
    assert namespace["config"] == config
    assert namespace["decision"].action == Action.BLOCK
    assert namespace["decision"].metadata["checks"]["groundedness"]["status"] == "failed"
    assert capsys.readouterr().out.strip() == "Answer unavailable."


def test_readme_quickstart_matches_displayed_output(capsys):
    from pathlib import Path

    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    code = readme.split("```python\n", 1)[1].split("```", 1)[0]
    expected = readme.split("```text\n", 1)[1].split("```", 1)[0]
    exec(code, {})
    assert capsys.readouterr().out == expected
