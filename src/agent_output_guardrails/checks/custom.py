"""Trusted application patterns. No user-defined labels or matched text in counts."""
from typing import Any


def compile_patterns(patterns: list[str] | None) -> tuple[Any, ...]:
    if patterns is None or patterns == []:
        return ()
    if not isinstance(patterns, list) or len(patterns) > 32:
        raise ValueError("Expected up to 32 custom patterns")
    try:
        import regex
    except ImportError as exc:
        raise ImportError("Install agent-output-guardrails[patterns] for custom patterns") from exc

    compiled = []
    for index, pattern in enumerate(patterns):
        if not isinstance(pattern, str) or not pattern.strip() or len(pattern) > 1024:
            raise ValueError(f"Invalid custom pattern at index {index}")
        try:
            rule = regex.compile(pattern)
            if rule.search("", timeout=0.05):
                raise ValueError("Empty match")
        except (regex.error, ValueError, OverflowError, RecursionError, TimeoutError):
            raise ValueError(f"Invalid custom pattern at index {index}") from None
        compiled.append(rule)
    return tuple(compiled)


def custom_spans(text, rules):
    for rule in rules:
        for match in rule.finditer(text, overlapped=True, timeout=0.05):
            start, end = match.span()
            if not 0 <= start < end <= len(text):
                raise ValueError("Custom rule needs a nonempty match")
            yield start, end, "custom"


def merge_custom(known, custom):
    """Keep the full union if a custom match covers part of another detection."""
    if not custom:
        return known
    groups = []
    for start, end, category in sorted([*known, *custom]):
        if groups and start < groups[-1][1]:
            left, right, _ = groups[-1]
            groups[-1] = (left, max(right, end), "custom")
        else:
            groups.append((start, end, category))
    return groups
