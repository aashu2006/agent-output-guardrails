import json
import logging
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Sequence

from pydantic import BaseModel

from agent_output_guardrails.aggregator import AggregatedResults
from agent_output_guardrails.base import Guardrail
from agent_output_guardrails.batch import ValidationItem, check_cancelled, offload, validate_items
from agent_output_guardrails.checks.groundedness import GroundednessChecker
from agent_output_guardrails.checks.personal_details import DETAIL_CATEGORIES
from agent_output_guardrails.checks.pii import OPTIONAL_CATEGORIES, SECRET_CATEGORIES, NameDetector, PIIScanner, _redact_text
from agent_output_guardrails.checks.schema import SchemaValidator, extract_fenced_json
from agent_output_guardrails.checks.toxicity import ToxicityScanner
from agent_output_guardrails.config import PolicyConfig
from agent_output_guardrails.policy import Action, Decision, PolicyEngine, _reason_codes
from agent_output_guardrails.providers import LLMProvider
from agent_output_guardrails.reask import ReaskEngine
from agent_output_guardrails.results import GuardrailResult

# One JSON line per decision when PolicyConfig.log_decisions is True. Built only from the
# decision's whitelisted metadata (check names, pass/error flags, counts) and timings:
# never the candidate, prompt, source, reason strings or PII values.
decision_log = logging.getLogger("agent_output_guardrails.decisions")

def _log_id(value: str | None) -> str:
    # A user-supplied request label can itself contain a phone number or email.
    if isinstance(value, str) and re.fullmatch(
        r"req-[0-9]{1,8}|[0-9a-fA-F]{32}|[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", value
    ):
        return value
    return uuid.uuid4().hex


class GuardrailEngine:
    """Coordinator: runs the pipeline and bounded re-ask loop.

    JSON mode (schema given): schema gate first, then PII / toxicity / groundedness in parallel
    on the parsed values.
    Free-text mode (schema=None): no schema gate; PII / toxicity / groundedness run in parallel
    on the plain text. PII MODIFY ships the redacted text. Both modes honor the missing-source policy.
    In free text, only groundedness failures can trigger a retry.
    """

    def __init__(
        self,
        schema: type[BaseModel] | None = None,
        config: PolicyConfig | None = None,
        toxicity_scanner: ToxicityScanner | None = None,
        groundedness_checker: GroundednessChecker | None = None,
        provider: LLMProvider | None = None,
        *,
        name_detector: NameDetector | None = None,
        check_workers: int = 2,
    ):
        if type(check_workers) is not int or check_workers < 1:
            raise ValueError("check_workers must be a positive integer")
        self.config = config or PolicyConfig()
        self.provider = provider
        self.schema_check = SchemaValidator(schema) if schema is not None else None
        if schema is None and set(self.config.enabled) == {"schema"}:
            raise ValueError("Schema-only validation requires a schema")
        if self.config.custom_patterns and "pii" not in self.config.enabled:
            raise ValueError("Custom patterns require the pii check")
        self.pii_check = PIIScanner(self.config.pii_categories, name_detector=name_detector,
                                    custom_patterns=self.config.custom_patterns)
        self.toxicity_check = toxicity_scanner or ToxicityScanner(
            threshold=self.config.toxicity_threshold
        )
        self._owns_groundedness = groundedness_checker is None
        self.groundedness_check = groundedness_checker or GroundednessChecker(
            t_low=self.config.groundedness_t_low,
            cache_source_embeddings=self.config.cache_source_embeddings,
            t_ground=self.config.groundedness_threshold,
            on_missing_source=self.config.groundedness_on_missing_source,
        )
        self.policy = PolicyEngine()
        # Threads are created on first submit. Keep ML concurrency bounded across requests.
        self._closed = False
        self._workers = ThreadPoolExecutor(max_workers=check_workers, thread_name_prefix="guardrails")

    def close(self) -> None:
        """Release workers after the last request."""
        self._closed = True
        self._workers.shutdown(wait=True)
        if self.config.cache_source_embeddings and self._owns_groundedness:
            self.groundedness_check.clear_source_cache()

    def __enter__(self) -> "GuardrailEngine":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    async def __aenter__(self) -> "GuardrailEngine":
        return self

    async def __aexit__(self, *exc: object) -> None:
        await offload(self.close)

    async def avalidate(self, candidate: str, context: dict | None = None,
                        source: str | None = None, retries_left: int = 0, **kwargs: Any) -> Decision:
        """Run validation off the event loop using the same policy as validate()."""
        return await offload(self.validate, candidate, context, source, retries_left, **kwargs)

    async def arun(self, prompt: str, context: dict | None = None,
                   source: str | None = None, request_id: str | None = None, **kwargs: Any) -> Decision:
        """Offload the whole bounded provider loop, including repairs."""
        return await offload(self.run, prompt, context, source, request_id, **kwargs)

    def validate_batch(self, items: Sequence[str | ValidationItem], *, concurrency: int = 4) -> list[Decision]:
        """Return one decision per input, in order. Does not invoke a provider."""
        if self._closed:
            raise RuntimeError("GuardrailEngine is closed")
        return validate_items(self, items, concurrency)

    async def avalidate_batch(self, items: Sequence[str | ValidationItem], *,
                              concurrency: int = 4) -> list[Decision]:
        """Run an ordered batch off the event loop."""
        return await offload(self.validate_batch, items, concurrency=concurrency)

    def _run_checks(
        self, candidate: str, checks: list[tuple[Guardrail, dict]],
    ) -> list[GuardrailResult]:
        # PII is first when enabled. Scan it locally while the ML checks run.
        inline = checks[0][0] is self.pii_check
        background = checks[1:] if inline else checks
        futures = [self._workers.submit(check.check, candidate, ctx) for check, ctx in background]
        results = [self.pii_check.check(candidate, checks[0][1])] if inline else []
        results.extend(future.result() for future in futures)
        return results

    @classmethod
    def from_yaml(cls, path: str, schema: type[BaseModel] | None = None, **kwargs: Any) -> "GuardrailEngine":
        """Builds an engine with settings from a YAML file (see config/default.yaml)."""
        return cls(schema=schema, config=PolicyConfig.from_yaml(path), **kwargs)

    def _log_decision(
        self, decision: Decision, request_id: str | None, attempt: int, *, free_text: bool,
    ) -> None:
        if not self.config.log_decisions or not decision_log.isEnabledFor(logging.INFO):
            return
        checks = decision.metadata.get("checks", {})
        record = {
            "event": "guardrail_decision",
            "request_id": _log_id(request_id),
            "mode": "text" if free_text else "json",
            "attempt": attempt if type(attempt) is int and attempt >= 0 else 0,
            "decision": decision.action.value,
            "failed_checks": [n for n, c in checks.items() if c.get("passed") is False or c.get("error")],
            "reason_codes": _reason_codes(decision),
            "timings_ms": {k: round(v * 1000.0, 3) for k, v in decision.timings.items()},
        }
        if "incident_id" in decision.metadata:
            record["incident_id"] = decision.metadata["incident_id"]
        decision_log.info(json.dumps(record), extra={"guardrail_decision": record})

    def validate(
        self,
        candidate: str,
        context: dict | None = None,
        source: str | None = None,
        retries_left: int = 0,
        *,
        schema: type[BaseModel] | None = None,
        request_id: str | None = None,
        attempt: int = 0,
    ) -> Decision:
        """Validate one candidate. A supplied schema overrides the engine schema for this call only."""
        if self._closed:
            raise RuntimeError("GuardrailEngine is closed")
        schema_check = self.schema_check if schema is None else SchemaValidator(schema)
        if schema_check is None:
            decision = self._validate_text(candidate, context, source, retries_left)
        else:
            decision = self._validate_json(candidate, context, source, retries_left, schema_check)
        self._log_decision(decision, request_id, attempt, free_text=schema_check is None)
        return decision

    def _validate_json(
        self,
        candidate: str,
        context: dict | None,
        source: str | None,
        retries_left: int,
        schema_check: SchemaValidator,
    ) -> Decision:
        timings: dict[str, float] = {}
        t0 = time.perf_counter()

        # stage 1: schema gate (sequential - everything depends on it)
        t = time.perf_counter()
        schema_result = schema_check.check(candidate)
        if (schema_result.metadata.get("errors")
                and (self.pii_check.patterns or not self.pii_check.categories.isdisjoint(
                    (*SECRET_CATEGORIES, *DETAIL_CATEGORIES)))):
            # Pydantic locations and custom validator messages can echo sensitive values
            # into the decision reason and the next provider request.
            schema_result.reason = "check required fields and value types"
        timings["schema"] = time.perf_counter() - t
        results = [schema_result]

        # What ships on ALLOW: the validated model's JSON (model_dump_json), never the raw
        # candidate, so undeclared fields and prose around a code fence never reach the user.
        output_text = candidate
        outside_text = None
        if schema_result.passed:
            output_text = schema_result.metadata["validated_json"]
            if schema_result.metadata.get("fence_stripped"):
                extracted = extract_fenced_json(candidate)
                if extracted is not None:
                    outside_text = extracted[1] or None

        # stage 2: remaining checks in parallel on the same immutable candidate
        parallel_checks = []
        if schema_result.passed:
            parsed_data = schema_result.metadata.get("parsed")
            if self.pii_check.patterns:
                # Include fields serialized from tuples, dates and custom model types.
                parsed_data = json.loads(output_text)

            if "pii" in self.config.enabled:
                parallel_checks.append(
                    (self.pii_check, {"parsed": parsed_data, "outside_text": outside_text,
                                      "fence_stripped": schema_result.metadata.get("fence_stripped")})
                )
            if "toxicity" in self.config.enabled:
                parallel_checks.append(
                    (self.toxicity_check, {"parsed": parsed_data})
                )
            if "groundedness" in self.config.enabled:
                src = source or (context or {}).get("source")
                parallel_checks.append((self.groundedness_check, {
                    "source": src, "parsed": parsed_data,
                    "on_missing_source": self.config.groundedness_on_missing_source,
                }))
        else:
            # schema failed: still screen the raw text so a toxic output is BLOCKed, never re-asked
            if "toxicity" in self.config.enabled:
                parallel_checks.append((self.toxicity_check, {}))
            if "pii" in self.config.enabled:
                parallel_checks.append((self.pii_check, {}))

        if parallel_checks:
            t = time.perf_counter()
            results.extend(self._run_checks(candidate, parallel_checks))
            timings["parallel"] = time.perf_counter() - t

        # stage 3: aggregate + decide
        t = time.perf_counter()
        decision = self.policy.decide(
            AggregatedResults(results=results), output_text, retries_left=retries_left
        )
        if decision.action == Action.MODIFY:
            # redacted declared fields -> back through the schema -> model_dump_json, same shape
            # as ALLOW. If redaction broke a field constraint, fail closed.
            try:
                decision.output = schema_check.schema.model_validate_json(
                    decision.output
                ).model_dump_json()
            except Exception:
                decision = Decision(
                    action=Action.BLOCK,
                    reason="PII redaction made the output invalid for the schema",
                    metadata={**decision.metadata, "redaction_invalid": True},
                )
        timings["policy"] = time.perf_counter() - t
        timings["total"] = time.perf_counter() - t0
        decision.timings = timings
        return decision

    @property
    def free_text(self) -> bool:
        return self.schema_check is None

    def _validate_text(
        self,
        candidate: str,
        context: dict | None,
        source: str | None,
        retries_left: int,
    ) -> Decision:
        """Free-text pipeline: no schema gate, every check runs on the raw text in parallel."""
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        candidate = candidate if isinstance(candidate, str) else str(candidate or "")

        if not candidate.strip():
            return Decision(action=Action.BLOCK, reason="empty response",
                            metadata={"checks": {}, "empty_response": True},
                            timings={"total": time.perf_counter() - t0})

        parallel_checks = []
        if "pii" in self.config.enabled:
            parallel_checks.append((self.pii_check, {}))
        if "toxicity" in self.config.enabled:
            parallel_checks.append((self.toxicity_check, {}))
        if "groundedness" in self.config.enabled:
            src = source or (context or {}).get("source")
            parallel_checks.append((self.groundedness_check, {
                "source": src, "on_missing_source": self.config.groundedness_on_missing_source,
            }))

        results: list[GuardrailResult] = []
        if parallel_checks:
            t = time.perf_counter()
            results = self._run_checks(candidate, parallel_checks)
            timings["parallel"] = time.perf_counter() - t

        t = time.perf_counter()
        decision = self.policy.decide(
            AggregatedResults(results=results), candidate, retries_left=retries_left
        )
        timings["policy"] = time.perf_counter() - t
        timings["total"] = time.perf_counter() - t0
        decision.timings = timings
        return decision

    def run(
        self,
        prompt: str,
        context: dict | None = None,
        source: str | None = None,
        request_id: str | None = None,
        **kwargs: Any,
    ) -> Decision:
        """Full Phase 2 closed loop: Provider call -> Validate -> Reask loop -> Final Decision.
        request_id labels every decision log line of this run (a random id when not given)."""
        if self._closed:
            raise RuntimeError("GuardrailEngine is closed")
        if self.provider is None:
            raise ValueError(
                "GuardrailEngine.run() requires an LLMProvider. Pass provider=... to __init__."
            )

        t_run_start = time.perf_counter()
        request_id = _log_id(request_id)
        reask_engine = ReaskEngine(
            provider=self.provider, max_retries=self.config.max_retries
        )

        def _provider_failure(exc: Exception) -> Decision:
            # provider crash -> fail closed, never escape run()
            decision = Decision(
                action=Action.BLOCK,
                reason=f"internal error in provider: {type(exc).__name__}",
                metadata={"attempts": reask_engine.attempts},
                timings={"total_run": time.perf_counter() - t_run_start},
            )
            self._log_decision(decision, request_id, reask_engine.attempts, free_text=self.free_text)
            return decision

        # 1. Initial generation
        check_cancelled()
        try:
            candidate = self.provider.complete(prompt, **kwargs)
        except Exception as exc:
            return _provider_failure(exc)

        # 2. Validation & bounded repair loop
        while True:
            check_cancelled()
            decision = self.validate(
                candidate=candidate,
                context=context,
                source=source,
                retries_left=reask_engine.retries_left,
                request_id=request_id,
                attempt=reask_engine.attempts,
            )

            # Check if re-ask should trigger
            if decision.action == Action.REASK and reask_engine.retries_left > 0:
                # never send raw PII back to the provider (toxic text never gets here:
                # toxicity is screened even on schema failure and BLOCKs first)
                # Context-dependent detections can differ on serialized JSON or a
                # malformed reply. Omit that reply entirely for extended PII policies.
                redacted_previous = None
                if (not self.pii_check.patterns and not self.pii_check.categories.intersection(OPTIONAL_CATEGORIES)
                        and "\\u" not in candidate):
                    redacted_previous, _ = _redact_text(candidate)
                check_cancelled()
                try:
                    candidate = reask_engine.reask(
                        original_prompt=prompt,
                        feedback=decision.reason,
                        source=source,
                        previous_candidate=redacted_previous,
                        free_text=self.free_text,
                        **kwargs,
                    )
                except Exception as exc:
                    return _provider_failure(exc)
                continue

            # Record cumulative metrics
            decision.metadata["attempts"] = reask_engine.attempts
            decision.timings["total_run"] = time.perf_counter() - t_run_start
            return decision
