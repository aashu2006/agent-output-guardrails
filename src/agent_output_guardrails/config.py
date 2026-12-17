from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PolicyConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    enabled: list[Literal["schema", "pii", "toxicity", "groundedness"]] = Field(
        default=["schema", "pii"], min_length=1
    )
    pii_categories: list[Literal[
        "email", "phone", "aadhaar", "pan", "card", "ip",
        "upi", "gstin", "ifsc", "passport", "driving_licence", "person_name", "bank_account", "address", "dob",
        "customer_id", "employee_id",
        "api_key", "password", "access_token", "otp", "pin", "cvv", "private_key", "connection_string",
    ]] = Field(
        default=["email", "phone", "aadhaar", "pan", "card", "ip",
                 "upi", "gstin", "ifsc", "passport", "driving_licence"], min_length=1
    )
    custom_patterns: list[str] = Field(default_factory=list, max_length=32, repr=False)
    cache_source_embeddings: bool = False
    groundedness_threshold: float = Field(0.7, ge=0, le=1)
    groundedness_t_low: float = Field(0.35, ge=0, le=1)
    # groundedness enabled but no source: "block" fails closed (default), "skip" passes
    groundedness_on_missing_source: Literal["block", "skip"] = "block"
    toxicity_threshold: float = Field(0.8, ge=0, le=1)
    max_retries: int = 2
    # one JSON line per decision on the "agent_output_guardrails.decisions" logger (off by default)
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
