from pathlib import Path
from typing import Literal

from pydantic import BaseModel


class PolicyConfig(BaseModel):
    enabled: list[str] = ["schema", "pii"]
    pii_categories: list[str] = ["email", "phone", "aadhaar", "pan", "card", "ip"]
    groundedness_threshold: float = 0.7
    groundedness_t_low: float = 0.35
    # groundedness enabled but no source: "block" fails closed (default), "skip" passes
    groundedness_on_missing_source: Literal["block", "skip"] = "block"
    toxicity_threshold: float = 0.8
    max_retries: int = 2
    # one JSON line per decision on the "guardrails.decisions" logger (off by default)
    log_decisions: bool = False

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PolicyConfig":
        """Loads a flat YAML mapping of PolicyConfig fields. Missing keys keep the code
        defaults; unknown keys raise ValueError so a typo never silently does nothing."""
        try:
            import yaml
        except ImportError as e:
            raise ImportError(
                "loading config from YAML requires PyYAML (pip install -e '.[config]')"
            ) from e

        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ValueError(f"config file {path} must hold a mapping of settings")

        unknown = sorted(set(data) - set(cls.model_fields))
        if unknown:
            raise ValueError(f"unknown config key(s) in {path}: {', '.join(map(str, unknown))}")
        return cls.model_validate(data)
