import re
import uuid
from enum import Enum
from pydantic import BaseModel, Field
from agent_output_guardrails.aggregator import AggregatedResults


class Action(str, Enum):
    ALLOW = "allow"
    MODIFY = "modify"
    REASK = "reask"
    BLOCK = "block"


class Decision(BaseModel):
    action: Action
    reason: str
    output: str | None = None
    timings: dict[str, float] = {}
    metadata: dict = Field(default_factory=dict)

    @property
    def reason_codes(self) -> list[str]:
        """Machine-readable outcomes shared with the API and decision logger."""
        return _reason_codes(self)


_FAIL_CODES = {"schema": "schema_invalid", "toxicity": "toxic", "groundedness": "ungrounded"}


def _reason_codes(decision: Decision) -> list[str]:
    """Stable machine codes for a decision (no free text, so nothing raw can leak)."""
    codes: list[str] = []
    checks = decision.metadata.get("checks", {})
    for name, summary in checks.items():
        counts = summary.get("counts", {})
        if summary.get("status") == "skipped":
            codes.append("groundedness_skipped_no_source")
        elif counts.get("unverified"):
            codes.append("groundedness_unverified")
        elif summary.get("error"):
            codes.append(f"{name}_error")
        elif not summary.get("passed"):
            if name == "groundedness" and counts.get("missing_source"):
                codes.append("missing_source")
            else:
                codes.append(_FAIL_CODES.get(name, f"{name}_failed"))
    if decision.metadata.get("empty_response"):
        codes.append("empty_response")
    if decision.action == Action.MODIFY:
        codes.append("pii_redacted")
    if decision.metadata.get("provider_error") or decision.reason.startswith("internal error in provider:"):
        codes.append("provider_error")
    if decision.action == Action.BLOCK:
        if decision.metadata.get("redaction_invalid"):
            codes.append("redaction_invalid")
        return codes or ["blocked"]
    return codes or ["all_passed"]


_SAFE_METRICS = frozenset({
    "score", "threshold", "t_low", "implied_threat", "fence_stripped", "prose_outside_fence",
    "missing_source", "unverified", "skipped", "sentences_total", "sentences_skipped",
    "claims_evaluated", "ungrounded_count", "source_chunks_total", "source_chunks_ranked",
    "source_truncated",
})
_SAFE_KEY = re.compile(r"^[a-z_]{1,32}$")


def _safe_counts(metadata: dict) -> dict:
    """Whitelist: only numeric/bool values (scores, counts, flags) and {category: int} count maps.
    Never parsed values, lists, or strings (which may carry raw text / PII)."""
    out: dict = {}
    for key, value in metadata.items():
        if key in _SAFE_METRICS and isinstance(value, (bool, int, float)):
            out[key] = value
        elif key in {"found", "undeclared"} and isinstance(value, dict) and all(
            isinstance(k, str) and _SAFE_KEY.match(k) and isinstance(v, int) and not isinstance(v, bool)
            for k, v in value.items()
        ):
            out[key] = dict(value)
    return out


def _safe_summary(agg: AggregatedResults) -> dict:
    checks = {}
    for r in agg.results:
        status = "passed" if r.passed else "failed"
        if r.error:
            status = "error"
        elif r.guardrail == "groundedness":
            if r.metadata.get("missing_source"):
                status = "skipped" if r.passed else "unverified"
            elif r.metadata.get("unverified"):
                status = "unverified"
        elif r.transformed_output is not None:
            status = "modified"
        summary: dict = {"status": status, "passed": None if status == "skipped" else r.passed,
                         "error": r.error}
        if r.score is not None:
            summary["score"] = r.score
        counts = _safe_counts(r.metadata)
        if counts:
            summary["counts"] = counts
        checks[r.guardrail] = summary
    return {"checks": checks}


class PolicyEngine:
    """Resolve check results into one decision with bounded repair attempts."""

    def decide(
        self,
        agg: AggregatedResults,
        candidate: str,
        retries_left: int = 0,
    ) -> Decision:
        # Whitelisted per-check summary only (never raw check metadata)
        collected_metadata: dict = _safe_summary(agg)

        # 1. koi check crash hua -> fail closed, uska semantic action nahi chalta
        for r in agg.results:
            if r.error:
                return Decision(
                    action=Action.BLOCK,
                    reason=f"internal error in {r.guardrail}",
                    metadata=collected_metadata,
                )

        # 2. toxicity fail -> BLOCK immediately with incident ID (precedence over everything)
        # Toxicity BLOCK > PII MODIFY > ALLOW
        toxicity = agg.get("toxicity")
        if toxicity and not toxicity.passed:
            incident_id = uuid.uuid4().hex[:8]
            collected_metadata["incident_id"] = incident_id
            return Decision(
                action=Action.BLOCK,
                reason=f"toxic content detected: incident_id={incident_id}",
                metadata=collected_metadata,
            )

        # 3. schema fail -> Phase 1 mein fail closed (re-ask Phase 2)
        schema = agg.get("schema")
        if schema and not schema.passed:
            if retries_left > 0:
                return Decision(
                    action=Action.REASK,
                    reason=f"schema validation failed: {schema.reason}",
                    metadata=collected_metadata,
                )
            return Decision(
                action=Action.BLOCK,
                reason=f"schema validation failed: {schema.reason}",
                metadata=collected_metadata,
            )

        # 4. groundedness fail -> Step 7: fail -> RE-ASK with source; budget out -> BLOCK
        groundedness = agg.get("groundedness")
        if groundedness and not groundedness.passed:
            # no source -> re-asking cannot help: fail closed straight away
            if groundedness.metadata.get("missing_source"):
                return Decision(
                    action=Action.BLOCK,
                    reason=f"cannot verify against source: {groundedness.reason}",
                    metadata=collected_metadata,
                )
            if retries_left > 0:
                return Decision(
                    action=Action.REASK,
                    reason=f"groundedness check failed: {groundedness.reason}",
                    metadata=collected_metadata,
                )
            return Decision(
                action=Action.BLOCK,
                reason=f"cannot verify against source: {groundedness.reason}",
                metadata=collected_metadata,
            )

        # 5. PII ne sanitized version propose kiya -> modify
        if agg.transformed_output is not None:
            return Decision(
                action=Action.MODIFY,
                reason="PII redacted",
                output=agg.transformed_output,
                metadata=collected_metadata,
            )

        # 6. sab clean -> allow
        return Decision(
            action=Action.ALLOW,
            reason=("groundedness skipped: no source" if groundedness and groundedness.metadata.get("missing_source")
                    else "all checks passed"),
            output=candidate,
            metadata=collected_metadata,
        )