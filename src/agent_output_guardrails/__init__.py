"""agent-output-guardrails: A safety and reliability layer for LLM responses."""

import logging

# library default: emit nothing unless the app configures logging
logging.getLogger("agent_output_guardrails").addHandler(logging.NullHandler())

from agent_output_guardrails.base import Guardrail
from agent_output_guardrails.results import GuardrailResult
from agent_output_guardrails.policy import Action, Decision, PolicyEngine
from agent_output_guardrails.config import PolicyConfig
from agent_output_guardrails.batch import ValidationItem
from agent_output_guardrails.engine import GuardrailEngine
from agent_output_guardrails.providers import LLMProvider, FakeProvider, GeminiProvider, ProviderError
from agent_output_guardrails.reask import ReaskEngine
from agent_output_guardrails.checks.schema import SchemaValidator
from agent_output_guardrails.checks.pii import PIIScanner, SECRET_CATEGORIES
from agent_output_guardrails.checks.toxicity import ToxicityScanner
from agent_output_guardrails.checks.groundedness import GroundednessChecker
from agent_output_guardrails.schema_builder import SchemaSpecError, build_model

__all__ = [
    "Guardrail",
    "GuardrailResult",
    "Action",
    "Decision",
    "PolicyEngine",
    "PolicyConfig",
    "GuardrailEngine",
    "ValidationItem",
    "LLMProvider",
    "FakeProvider",
    "GeminiProvider",
    "ProviderError",
    "ReaskEngine",
    "SchemaValidator",
    "PIIScanner",
    "SECRET_CATEGORIES",
    "ToxicityScanner",
    "GroundednessChecker",
    "SchemaSpecError",
    "build_model",
]
