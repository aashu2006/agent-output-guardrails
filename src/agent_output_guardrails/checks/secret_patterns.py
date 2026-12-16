"""Local output redaction heuristics. No credential lookup or validation."""

import re
from collections.abc import Iterator

# A boundary or underscore allows names like SERVICE_API_KEY without matching "monkey".
_LABELS = {
    "private_key": r"private[ _-]?key",
    "connection_string": r"(?:database|db)[ _-]?(?:url|uri|dsn)|connection[ _-]?string",
    "api_key": r"api[ _-]?key",
    "access_token": r"(?:(?:access|refresh|auth|id|session|bearer)[ _-]?)?token|client[ _-]?secret",
    "otp": r"otp|one[ _-]?time[ _-]?(?:password|code)|verification[ _-]?code",
    "password": r"password|passwd|pwd",
    "pin": r"pin",
    "cvv": r"cvv2?|cvc2?",
}
SECRET_CATEGORIES = tuple(_LABELS)
_BOUNDARY = r"(?:\b|(?<=_))"
_FIELDS = {name: re.compile(_BOUNDARY + f"(?:{label})" + r"\Z", re.I)
           for name, label in _LABELS.items()}
_CODES = {"otp": (4, 8), "pin": (4, 6), "cvv": (3, 4)}
# Match the label first, then read the value separately so quoted passwords can
# contain spaces, punctuation and escaped quotes.
_LABEL = re.compile(
    _BOUNDARY + "(?:" + "|".join(f"(?P<{k}>{v})" for k, v in _LABELS.items()) + ")"
    + r"""\b["']?(?:[ \t]+for[ \t]+(?:login|verification))?[ \t]*(?:(?:is\b[ \t]*)?[:=][ \t]*|is\b[ \t]+|(?=\d))""", re.I
)
_CODE = re.compile(r"\d(?:[ -]?\d){2,7}(?![ -]?\d|\w)")
_OTP_BEFORE = re.compile(
    r"(?<![\w-])(\d(?:[ -]?\d){3,7})[ \t]+is[ \t]+(?:your[ \t]+)?(?:login[ \t]+)?"
    + f"(?:{_LABELS['otp']})" + r"\b", re.I
)
_WORD = re.compile(r"""[^\s,;"'\x60<>]+""")
_BEARER = re.compile(r"\bBearer[ \t]+([\w.~+/=-]{8,})", re.I)
_JWT = re.compile(r"\beyJ[\w-]{5,}\.[\w-]{6,}\.[\w-]{6,}")
_KEY = re.compile(r"(?<![\w-])(?:sk-[\w-]{20,}|AIza[\w-]{35}|(?:sk|rk)_(?:live|test)_[\w-]{16,})(?![\w-])")
_TOKEN = re.compile(r"(?<![\w-])(?:gh[pousr]_|github_pat_|xox[baprs]-)[\w-]{20,}")
_DATABASE = re.compile(
    r"""\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis[s]?|mssql|sqlserver)"""
    r"""(?:\+[\w-]+)?://[^\s"'\x60<>]+""", re.I
)
_DSN = re.compile(r"""\b(?:server|data source|host)=[^;\s"']+(?:;[ \t]*\w[\w ]*=[^;"'\r\n]*)+""", re.I)
_PEM = re.compile(r"-----BEGIN ((?:[A-Z0-9-]+ )*PRIVATE KEY)-----")
_REDACTED = re.compile(r"\[REDACTED_[A-Z_]+\]")


def _code_ok(category: str, value: str) -> bool:
    low, high = _CODES[category]
    return low <= len(value.replace(" ", "").replace("-", "")) <= high


def secret_field(key: str, value: str, categories: frozenset[str]) -> str | None:
    """Only called for scalar fields in decoded JSON."""
    if not value or _REDACTED.fullmatch(value):
        return None
    for category, pattern in _FIELDS.items():
        if category in categories and pattern.search(key):
            if category in _CODES and not (_CODE.fullmatch(value) and _code_ok(category, value)):
                continue
            return category
    return None


def _quoted_end(text: str, start: int) -> int:
    quote = text[start - 1]
    pos = start
    while pos < len(text) and text[pos] != quote:
        pos += 2 if text[pos] == "\\" else 1
    return min(pos, len(text))


def _assignments(text: str, categories: frozenset[str]) -> Iterator[tuple[int, int, str]]:
    cursor = 0
    while match := _LABEL.search(text, cursor):
        category = match.lastgroup
        cursor = match.end()
        if category not in categories or cursor == len(text):
            continue
        quoted = text[cursor] in "'\"\x60"
        start = cursor + int(quoted)
        if category in _CODES:
            number = _CODE.match(text, start)
            if not number or not _code_ok(category, number.group()):
                continue
            end = number.end()
        elif quoted:
            end = _quoted_end(text, start)
        else:
            word = _WORD.match(text, start)
            if not word:
                continue
            value = word.group()
            if category != "password":
                value = value.rstrip(".!?)")
            if category in {"api_key", "access_token"} and len(value) < 12:
                continue
            if category == "password" and match.group().strip().lower().endswith(" is"):
                if value.rstrip(".,!?").lower() in {
                    "required", "incorrect", "invalid", "expired", "missing", "wrong", "weak", "not",
                }:
                    continue
            end = start + len(value)
        if end > start and not _REDACTED.fullmatch(text, start, end):
            yield start, end, category
            cursor = end


def secret_spans(text: str, categories: frozenset[str]) -> list[tuple[int, int, str]]:
    spans = []
    if "private_key" in categories:
        cursor = 0
        while match := _PEM.search(text, cursor):
            footer = f"-----END {match[1]}-----"
            pos = text.find(footer, match.end())
            # Truncated model outputs must not return a partial private key.
            cursor = len(text) if pos < 0 else pos + len(footer)
            spans.append((match.start(), cursor, "private_key"))
    if "connection_string" in categories:
        for match in _DSN.finditer(text):
            if re.search(r";[ \t]*(?:password|pwd)=", match.group(), re.I):
                spans.append((*match.span(), "connection_string"))
        for match in _DATABASE.finditer(text):
            uri = match.group().rstrip(".,!?)")
            if "@" in uri or re.search(r"[?&;](?:password|pwd|token)=", uri, re.I):
                spans.append((match.start(), match.start() + len(uri), "connection_string"))
    if "otp" in categories:
        spans.extend((*m.span(1), "otp") for m in _OTP_BEFORE.finditer(text))
    if "access_token" in categories:
        for match in _BEARER.finditer(text):
            value = match[1].rstrip(".")
            if len(value) >= 8:
                spans.append((match.start(1), match.start(1) + len(value), "access_token"))
        for pattern in (_JWT, _TOKEN):
            spans.extend((*m.span(), "access_token") for m in pattern.finditer(text))
    if "api_key" in categories:
        spans.extend((*m.span(), "api_key") for m in _KEY.finditer(text))
    spans.extend(_assignments(text, categories))

    # Keep the entire union, even if a labelled value overlaps a more specific
    # detection. Dropping one span could expose a credential prefix or suffix.
    merged = []
    for start, end, category in sorted(spans, key=lambda s: (s[0], -s[1])):
        if merged and start < merged[-1][1]:
            left, right, label = merged[-1]
            merged[-1] = (left, max(right, end), label)
        else:
            merged.append((start, end, category))
    return merged
