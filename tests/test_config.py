"""YAML config loading for PolicyConfig / GuardrailEngine."""
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from agent_output_guardrails.config import PolicyConfig
from agent_output_guardrails.engine import GuardrailEngine
from agent_output_guardrails.policy import Action
from agent_output_guardrails.providers import FakeProvider

pytest.importorskip("yaml")

DEFAULT_YAML = Path(__file__).resolve().parent.parent / "config" / "default.yaml"


class User(BaseModel):
    name: str


def _write(tmp_path, text: str) -> Path:
    p = tmp_path / "guardrails.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_default_yaml_matches_code_defaults():
    assert PolicyConfig.from_yaml(DEFAULT_YAML) == PolicyConfig()


def test_default_yaml_lists_every_setting():
    import yaml
    data = yaml.safe_load(DEFAULT_YAML.read_text())
    assert set(data) == set(PolicyConfig.model_fields)


def test_code_defaults_work_without_a_file():
    engine = GuardrailEngine(User)
    assert engine.config == PolicyConfig()
    assert engine.validate('{"name": "Ravi"}').action == Action.ALLOW


def test_engine_from_yaml_wires_thresholds_into_checks(tmp_path):
    path = _write(tmp_path, """
enabled: [schema, pii, toxicity, groundedness]
toxicity_threshold: 0.6
groundedness_threshold: 0.9
groundedness_t_low: 0.2
groundedness_on_missing_source: skip
max_retries: 0
""")
    engine = GuardrailEngine.from_yaml(path, schema=User)
    assert engine.config.enabled == ["schema", "pii", "toxicity", "groundedness"]
    assert engine.toxicity_check.threshold == 0.6
    assert engine.groundedness_check.t_ground == 0.9
    assert engine.groundedness_check.t_low == 0.2
    assert engine.groundedness_check.on_missing_source == "skip"
    assert engine.config.max_retries == 0


def test_partial_file_keeps_other_defaults(tmp_path):
    cfg = PolicyConfig.from_yaml(_write(tmp_path, "max_retries: 5\n"))
    assert cfg.max_retries == 5
    assert cfg.model_dump(exclude={"max_retries"}) == PolicyConfig().model_dump(exclude={"max_retries"})


def test_empty_file_is_all_defaults(tmp_path):
    assert PolicyConfig.from_yaml(_write(tmp_path, "# nothing set\n")) == PolicyConfig()


def test_reask_budget_from_yaml_limits_provider_calls(tmp_path):
    path = _write(tmp_path, "max_retries: 1\n")
    provider = FakeProvider(responses=["not json", "still not json", "unused"])
    engine = GuardrailEngine.from_yaml(path, schema=User, provider=provider)
    d = engine.run("make a user")
    assert d.action == Action.BLOCK
    assert provider.call_count == 2


def test_missing_source_skip_from_yaml(tmp_path):
    path = _write(tmp_path, "enabled: [schema, groundedness]\ngroundedness_on_missing_source: skip\n")
    engine = GuardrailEngine.from_yaml(path, schema=User)
    assert engine.validate('{"name": "Ravi"}').action == Action.ALLOW


def test_missing_source_block_from_yaml(tmp_path):
    path = _write(tmp_path, "enabled: [schema, groundedness]\ngroundedness_on_missing_source: block\n")
    engine = GuardrailEngine.from_yaml(path, schema=User)
    assert engine.validate('{"name": "Ravi"}').action == Action.BLOCK


def test_unknown_key_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="toxicity_treshold"):
        PolicyConfig.from_yaml(_write(tmp_path, "toxicity_treshold: 0.5\n"))


def test_bad_value_is_rejected(tmp_path):
    with pytest.raises(ValidationError):
        PolicyConfig.from_yaml(_write(tmp_path, "groundedness_on_missing_source: maybe\n"))


def test_non_mapping_file_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="mapping"):
        PolicyConfig.from_yaml(_write(tmp_path, "- schema\n- pii\n"))


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        PolicyConfig.from_yaml(tmp_path / "nope.yaml")


@pytest.mark.parametrize("kwargs", [
    {"enabled": ["pii", "groundednes"]}, {"enabled": []}, {"pii_categories": ["emali"]},
    {"toxicity_threshold": 1.2}, {"groundedness_threshold": -0.1},
    {"groundedness_t_low": float("nan")}, {"toxicity_treshold": 0.5},
])
def test_invalid_policy_fails_at_construction(kwargs):
    with pytest.raises(ValidationError):
        PolicyConfig(**kwargs)


def test_unknown_yaml_check(tmp_path):
    with pytest.raises(ValidationError):
        PolicyConfig.from_yaml(_write(tmp_path, "enabled: [pii, groundednes]"))


def test_schema_only_needs_a_schema():
    with pytest.raises(ValueError, match="requires a schema"):
        GuardrailEngine(config=PolicyConfig(enabled=["schema"]))


def test_selected_pii_categories_apply_to_text_and_json():
    config = PolicyConfig(pii_categories=["email"])
    for schema, answer in [(None, "a@example.com 9876543210"), (User, '{"name":"a@example.com 9876543210"}')]:
        d = GuardrailEngine(schema, config).validate(answer)
        assert d.action == Action.MODIFY
        assert "[REDACTED_EMAIL] 9876543210" in d.output
        assert d.metadata["checks"]["pii"]["status"] == "modified"
