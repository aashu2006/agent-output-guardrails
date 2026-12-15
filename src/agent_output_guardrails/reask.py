import re
from typing import Any
from agent_output_guardrails.providers import LLMProvider


# Any bracketed section-header-like token, any case: [REFERENCE CONTEXT], [Reference Context],
# [ previous response ], [SYSTEM], [instructions/override]. JSON arrays ([1, 2], ["a"]) don't match.
_BRACKET_HEADER = re.compile(r"\[\s*([A-Za-z][A-Za-z0-9 _/\-]{0,60}?)\s*\]")


def _sanitize_untrusted_prompt_text(text: str) -> str:
    """Neutralizes spoofed delimiter headers in untrusted text (model output, feedback, RAG source)."""
    return _BRACKET_HEADER.sub(r"(\1)", text.strip())


class ReaskEngine:
    """Manages the bounded self-correction loop when a guardrail fails with Action.REASK."""

    def __init__(self, provider: LLMProvider, max_retries: int = 2):
        self.provider = provider
        self.max_retries = max(0, max_retries)
        self.attempts: int = 0

    @property
    def retries_left(self) -> int:
        """Returns the number of retry attempts remaining."""
        return max(0, self.max_retries - self.attempts)

    def build_repair_prompt(
        self,
        original_prompt: str,
        feedback: str,
        source: str | None = None,
        previous_candidate: str | None = None,
        free_text: bool = False,
    ) -> str:
        """Constructs an unambiguous repair prompt with original context and actionable feedback."""
        safe_feedback = _sanitize_untrusted_prompt_text(feedback)
        parts = [
            original_prompt.strip(),
            "\n[VALIDATION FEEDBACK]",
            f"Your previous response failed validation:\n{safe_feedback}",
        ]
        if previous_candidate and str(previous_candidate).strip():
            safe_candidate = _sanitize_untrusted_prompt_text(str(previous_candidate))
            parts.extend([
                "\n[PREVIOUS RESPONSE]",
                safe_candidate,
            ])
        parts.append(
            "Please return a corrected plain-text response that fixes the problem above. "
            "If reference context is given, state only facts it supports and leave out anything "
            "it does not cover (do not comment on what it is missing)."
            if free_text else
            "Please return a corrected response strictly adhering to the required schema and constraints."
        )
        if source and str(source).strip():
            safe_source = _sanitize_untrusted_prompt_text(str(source))
            parts.extend([
                "\n[REFERENCE CONTEXT]",
                safe_source,
                "Ensure your entire response is strictly grounded in this reference context.",
            ])
        return "\n".join(parts)

    def reask(
        self,
        original_prompt: str,
        feedback: str,
        source: str | None = None,
        previous_candidate: str | None = None,
        free_text: bool = False,
        **kwargs: Any,
    ) -> str:
        """Increments attempt counter, builds repair prompt, and requests a corrected completion."""
        if self.retries_left <= 0:
            raise RuntimeError(
                f"Cannot reask: retry budget exhausted ({self.attempts}/{self.max_retries} attempts made)"
            )
        self.attempts += 1
        repair_prompt = self.build_repair_prompt(
            original_prompt=original_prompt,
            feedback=feedback,
            source=source,
            previous_candidate=previous_candidate,
            free_text=free_text,
        )
        return self.provider.complete(repair_prompt, **kwargs)
