"""Execute snippets built from synthetic fixtures only."""
import json
import re
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from deploy.streamlit.python_example import python_example
from agent_output_guardrails import Action, PolicyConfig


def test_quickstart(capsys):
    runpy.run_module("examples.quickstart", run_name="__main__")
    assert capsys.readouterr().out.splitlines() == [
        "Your refund is on the way.",
        "Email [REDACTED_EMAIL] for help.",
        "Answer unavailable.",
    ]


def test_core_example_runs_without_ml(capsys):
    install, code = python_example(PolicyConfig(), None, False)
    assert install == "python -m pip install agent-output-guardrails"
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
    assert install == 'python -m pip install "agent-output-guardrails[ml]"'
    assert "groundedness" not in code and "source" not in code
    assert "toxicity_threshold=0.72" in code and "pii_categories=['phone']" in code
    compile(code, "<example>", "exec")


@pytest.mark.slow
def test_groundedness_example_falls_back_when_blocked(capsys):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    config = PolicyConfig(enabled=["pii", "groundedness"], groundedness_on_missing_source="skip")
    install, code = python_example(config, None, True)
    assert install == 'python -m pip install "agent-output-guardrails[ml]"'
    namespace = {}
    exec(code, namespace)
    assert namespace["config"] == config
    assert namespace["decision"].action == Action.BLOCK
    assert namespace["decision"].metadata["checks"]["groundedness"]["status"] == "failed"
    assert capsys.readouterr().out.strip() == "Answer unavailable."


@pytest.mark.parametrize("filename", ["README.md", "docs/PYPI.md"])
def test_readme_quickstart_matches_displayed_output(capsys, filename):
    readme = (Path(__file__).resolve().parents[1] / filename).read_text(encoding="utf-8")
    code = readme.split("```python\n", 1)[1].split("```", 1)[0]
    expected = readme.split("```text\n", 1)[1].split("```", 1)[0]
    exec(code, {})
    assert capsys.readouterr().out == expected


def test_core_import_is_independent_of_guardrails(tmp_path):
    src = Path(__file__).resolve().parents[1] / "src"
    code = """
import sys
sys.path.insert(0, sys.argv[1])
sys.modules['guardrails'] = None
from agent_output_guardrails import GuardrailEngine

with GuardrailEngine() as engine:
    assert engine.validate('Hello').output == 'Hello'
"""
    subprocess.run([sys.executable, "-I", "-c", code, str(src)], cwd=tmp_path, check=True)


def test_playground_pins_sdk_with_current_import_name():
    # A moving Git ref can leave Cloud using a cached pre-rename installation.
    path = Path(__file__).resolve().parents[1] / "deploy/streamlit/requirements.txt"
    sdk = [line for line in path.read_text().splitlines() if line.startswith("agent-output-guardrails")]
    assert len(sdk) == 1
    match = re.fullmatch(r"agent-output-guardrails\[([^]]+)\]==(\d+)\.\d+\.\d+", sdk[0])
    assert match and int(match[2]) >= 2
    assert {"ml", "llm", "ner"} <= set(match[1].split(","))
    assert sdk[0].endswith("==2.1.0")
    assert "en-core-web-sm @ https://" in path.read_text()
