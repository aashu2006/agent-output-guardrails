import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from pydantic import BaseModel

from guardrails.aggregator import AggregatedResults
from guardrails.checks.groundedness import GroundednessChecker
from guardrails.checks.pii import PIIScanner, _redact_text
from guardrails.checks.schema import SchemaValidator, extract_fenced_json
from guardrails.checks.toxicity import ToxicityScanner
from guardrails.config import PolicyConfig
from guardrails.policy import Action, Decision, PolicyEngine
from guardrails.providers import LLMProvider
from guardrails.reask import ReaskEngine
from guardrails.results import GuardrailResult


class GuardrailEngine:
    """Coordinator: runs the pipeline and bounded re-ask loop.

    JSON mode (schema given): schema gate first, then PII / toxicity / groundedness in parallel
    on the parsed values.
    Free-text mode (schema=None): no schema gate; PII / toxicity / groundedness run in parallel
    on the plain text. PII MODIFY ships the redacted text. Groundedness is not run at all when
    no source is given (reported as skipped). Re-ask only fires for groundedness failures
    (toxicity always BLOCKs).
    """

    def __init__(
        self,
        schema: type[BaseModel] | None = None,
        config: PolicyConfig | None = None,
        toxicity_scanner: ToxicityScanner | None = None,
        groundedness_checker: GroundednessChecker | None = None,
        provider: LLMProvider | None = None,
    ):
        self.config = config or PolicyConfig()
        self.provider = provider
        self.schema_check = SchemaValidator(schema) if schema is not None else None
        self.pii_check = PIIScanner()
        self.toxicity_check = toxicity_scanner or ToxicityScanner(
            threshold=self.config.toxicity_threshold
        )
        self.groundedness_check = groundedness_checker or GroundednessChecker(
            t_low=self.config.groundedness_t_low,
            t_ground=self.config.groundedness_threshold,
            on_missing_source=self.config.groundedness_on_missing_source,
        )
        self.policy = PolicyEngine()

    def validate(
        self,
        candidate: str,
        context: dict | None = None,
        source: str | None = None,
        retries_left: int = 0,
    ) -> Decision:
        if self.schema_check is None:
            return self._validate_text(candidate, context, source, retries_left)

        timings: dict[str, float] = {}
        t0 = time.perf_counter()

        # stage 1: schema gate (sequential - everything depends on it)
        t = time.perf_counter()
        schema_result = self.schema_check.check(candidate)
        timings["schema"] = time.perf_counter() - t
        results = [schema_result]

        # What ships on ALLOW/MODIFY: the JSON itself. If the schema gate had to pull it out of a
        # code fence, ship the extracted JSON and never the raw candidate (prose is dropped).
        output_text = candidate
        outside_text = None
        if schema_result.passed and schema_result.metadata.get("fence_stripped"):
            extracted = extract_fenced_json(candidate)
            if extracted is not None:
                output_text, outside_text = extracted[0], (extracted[1] or None)

        # stage 2: remaining checks in parallel on the same immutable candidate
        parallel_checks = []
        if schema_result.passed:
            parsed_data = schema_result.metadata.get("parsed")

            if "pii" in self.config.enabled:
                parallel_checks.append(
                    (self.pii_check, {"parsed": parsed_data, "outside_text": outside_text})
                )
            if "toxicity" in self.config.enabled:
                parallel_checks.append(
                    (self.toxicity_check, {"parsed": parsed_data})
                )
            if "groundedness" in self.config.enabled:
                src = source or (context or {}).get("source")
                parallel_checks.append(
                    (self.groundedness_check, {"source": src, "parsed": parsed_data})
                )
        else:
            # schema failed: still screen the raw text so a toxic output is BLOCKed, never re-asked
            if "toxicity" in self.config.enabled:
                parallel_checks.append((self.toxicity_check, {}))
            if "pii" in self.config.enabled:
                parallel_checks.append((self.pii_check, {}))

        if parallel_checks:
            t = time.perf_counter()
            with ThreadPoolExecutor(max_workers=3) as pool:
                futures = [
                    pool.submit(check.check, candidate, ctx)
                    for check, ctx in parallel_checks
                ]
                results.extend(f.result() for f in futures)
            timings["parallel"] = time.perf_counter() - t

        # stage 3: aggregate + decide
        t = time.perf_counter()
        decision = self.policy.decide(
            AggregatedResults(results=results), output_text, retries_left=retries_left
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

        results: list[GuardrailResult] = []
        parallel_checks = []
        if "pii" in self.config.enabled:
            parallel_checks.append((self.pii_check, {}))
        if "toxicity" in self.config.enabled:
            parallel_checks.append((self.toxicity_check, {}))
        if "groundedness" in self.config.enabled:
            src = source or (context or {}).get("source")
            if src is not None and str(src).strip():
                parallel_checks.append((self.groundedness_check, {"source": src}))
            else:
                # nothing to verify against: skip without touching the models
                results.append(GuardrailResult(
                    guardrail="groundedness", passed=True,
                    reason="skipped: no source",
                    metadata={"skipped": True, "missing_source": True},
                ))

        if parallel_checks:
            t = time.perf_counter()
            with ThreadPoolExecutor(max_workers=3) as pool:
                futures = [
                    pool.submit(check.check, candidate, ctx)
                    for check, ctx in parallel_checks
                ]
                results = [f.result() for f in futures] + results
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
        **kwargs: Any,
    ) -> Decision:
        """Full Phase 2 closed loop: Provider call -> Validate -> Reask loop -> Final Decision."""
        if self.provider is None:
            raise ValueError(
                "GuardrailEngine.run() requires an LLMProvider. Pass provider=... to __init__."
            )

        t_run_start = time.perf_counter()
        reask_engine = ReaskEngine(
            provider=self.provider, max_retries=self.config.max_retries
        )

        def _provider_failure(exc: Exception) -> Decision:
            # provider crash -> fail closed, never escape run()
            return Decision(
                action=Action.BLOCK,
                reason=f"internal error in provider: {type(exc).__name__}",
                metadata={"attempts": reask_engine.attempts},
                timings={"total_run": time.perf_counter() - t_run_start},
            )

        # 1. Initial generation
        try:
            candidate = self.provider.complete(prompt, **kwargs)
        except Exception as exc:
            return _provider_failure(exc)

        # 2. Validation & bounded repair loop
        while True:
            decision = self.validate(
                candidate=candidate,
                context=context,
                source=source,
                retries_left=reask_engine.retries_left,
            )

            # Check if re-ask should trigger
            if decision.action == Action.REASK and reask_engine.retries_left > 0:
                # never send raw PII back to the provider (toxic text never gets here:
                # toxicity is screened even on schema failure and BLOCKs first)
                redacted_previous, _ = _redact_text(candidate)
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
