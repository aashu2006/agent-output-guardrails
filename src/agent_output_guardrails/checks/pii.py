import json
import re
from collections.abc import Callable, Iterable
from functools import lru_cache
from threading import Lock

from agent_output_guardrails.base import Guardrail
from agent_output_guardrails.checks.custom import compile_patterns, custom_spans, merge_custom
from agent_output_guardrails.checks.contact_patterns import contact_spans, upi_field
from agent_output_guardrails.checks.indic_ner import IndicDetector
from agent_output_guardrails.checks.name_context import person_offsets
from agent_output_guardrails.checks.personal_details import DETAIL_CATEGORIES, detail_field, detail_spans
from agent_output_guardrails.checks.schema import extract_fenced_json
from agent_output_guardrails.checks.secret_patterns import SECRET_CATEGORIES, secret_field, secret_spans
from agent_output_guardrails.results import GuardrailResult

# Zero-width / invisible chars. Matching runs on a copy with these removed; redaction is
# applied to the ORIGINAL text, so ZWJ emoji outside a PII span are left intact.
INVISIBLE_CHARS = frozenset("\u200b\u200c\u200d\u2060\ufeff\u00ad")

# order = priority: overlap hone pe upar wala jeet ta hai
PATTERNS = {
    # Match the entire identifier before phone, PAN or card patterns see a substring.
    "upi": re.compile(
        r"(?<![\w.+-])[\w.-]{2,64}@(?:upi|ybl|ibl|axl|paytm|oksbi|okhdfcbank|okicici|"
        r"okaxis|okbizaxis|yesbank|yesbankltd|kotak|hdfcbank|indus|aubank|barodampay|pnb|ptaxis|pthdfc|ptsbi|ptyes|apl|ikwik|fam|freecharge|sbi|axisbank|icici)"
        r"(?![\w-]|\.\w)", re.I
    ),
    "gstin": re.compile(r"\b[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b", re.I),
    "ifsc": re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b", re.I),
    "driving_licence": re.compile(r"\b[A-Z]{2}[ -]?[0-9]{2}[ -]?(?:19|20)[0-9]{2}[ -]?[0-9]{7}\b", re.I),
    "passport": re.compile(r"\b[A-Z][0-9]{7}\b", re.I),
    "card": re.compile(r"\b\d(?:[ -]?\d){12,18}\b"),
    "aadhaar": re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b"),
    "phone": re.compile(
        r"(?<!\d)(?<!\d[ .-])(?:\+91[ .-]?|0)?(?:"
        r"\(\d{3}\)[ .-]?\d{3}[ .-]?\d{4}|"        # (987) 654-3210
        r"\d{10}|"                                  # 9876543210 (contiguous, as before)
        # separated forms must look like a mobile number (starts 6-9) in a phone grouping,
        # so IDs / decimals / dates / versions ("12345 67890", "3.141592653") are not phones
        r"[6-9](?:[ .-]\d){9}|"                     # 9 8 7 6 5 4 3 2 1 0 / 9.8.7...
        r"[6-9]\d{4}[ .-]\d{5}|"                    # 98765 43210
        r"[6-9]\d{2}[ .-]\d{3}[ .-]\d{4}"           # 987-654-3210 / 987.654.3210
        r")(?![ .-]?\d)"
    ),
    "email": re.compile(
        r"(?:"
        r"[\w.+-]+(?:@|\s*(?:\[at\]|\(at\))\s*)[\w-]+(?:(?:\.|\s*(?:\[dot\]|\(dot\))\s*)[\w-]+)+|"
        # worded "john at gmail dot com": local part needs a letter, domain labels start with a
        # letter and the TLD is alphabetic -> "gate 4 at 10 dot 30" is not an email
        r"[\w.+-]*[a-z][\w.+-]*\s+at\s+[a-z][\w-]*(?:\s+dot\s+[a-z][\w-]*)*\s+dot\s+[a-z]{2,}\b"
        r")",
        re.IGNORECASE,
    ),
    "pan": re.compile(r"\b[A-Za-z]{5}\d{4}[A-Za-z]\b"),
    # exactly 4 octets, not part of a longer dotted run (so "1.2.3.4.5.6.7.8.9.0" is not an IP)
    "ip": re.compile(r"(?<!\d)(?<!\d\.)(?:\d{1,3}\.){3}\d{1,3}(?!\.?\d)"),
}

# PAN 4th char = holder type. Uppercase PAN shape is always flagged; a lower/mixed-case
# match needs a valid holder type or a nearby keyword (so "sales2024q" is not a PAN).
PAN_HOLDER_TYPES = frozenset("PCHFATBLJG")
PAN_CONTEXT = re.compile(r"\b(?:pan|tax|taxpayer|identifier|id|permanent\s+account)\b", re.I)


def _pan_plausible(text: str, m: re.Match) -> bool:
    value = m.group()
    if value.isupper():
        return True
    if value[3].upper() in PAN_HOLDER_TYPES:
        return True
    return bool(PAN_CONTEXT.search(text[max(0, m.start() - 40):m.start()]))


# Account length alone is ambiguous. Require a nearby label or a JSON field name.
_ACCOUNT_LABEL = (
    r"(?:(?:bank[ _-]*account|a/c|acct)(?:[ _-]*(?:number|no\.?))?|account[ _-]*(?:number|no\.?))"
)
_ACCOUNT_DIGITS = re.compile(r"\d(?:[ -]?\d){8,17}")
_ACCOUNT = re.compile(
    rf"""\b{_ACCOUNT_LABEL}["']?\s*(?:is\b\s*)?(?:[:=#-]\s*)?["']?"""
    rf"(?P<number>{_ACCOUNT_DIGITS.pattern})(?![ -]?\d|[\w@])",
    re.I,
)
_ACCOUNT_KEY = re.compile(_ACCOUNT_LABEL, re.I)
OPTIONAL_CATEGORIES = frozenset({"bank_account", "person_name", *SECRET_CATEGORIES, *DETAIL_CATEGORIES})
_MODEL_LOCK = Lock()


@lru_cache(maxsize=1)
def _name_model():
    # Import only on opt-in. Never download a model while processing a reply.
    import en_core_web_sm

    return en_core_web_sm.load(exclude=["parser", "tagger", "attribute_ruler", "lemmatizer"])


def _person_spans(text: str) -> list[tuple[int, int, str]]:
    # spaCy memory zones clear per-request vocabulary. No Doc or Span escapes.
    with _MODEL_LOCK:
        model = _name_model()
        with model.memory_zone():
            return [(start, end, "person_name") for start, end in person_offsets(text, model)]


REPLACEMENTS = {
    **{name: f"[REDACTED_{name.upper()}]" for name in (*SECRET_CATEGORIES, *DETAIL_CATEGORIES)},
    "person_name": "[PERSON_NAME]",
    "bank_account": "[REDACTED_BANK_ACCOUNT]",
    "upi": "[REDACTED_UPI]",
    "gstin": "[REDACTED_GSTIN]",
    "ifsc": "[REDACTED_IFSC]",
    "passport": "[REDACTED_PASSPORT]",
    "driving_licence": "[REDACTED_DL]",
    "card": "[REDACTED_CARD]",
    "aadhaar": "[REDACTED_ID]",
    "phone": "[REDACTED_PHONE]",
    "email": "[REDACTED_EMAIL]",
    "pan": "[REDACTED_ID]",
    "ip": "[REDACTED_IP]",
}

def _luhn_valid(digits: str) -> bool:
    """Card checksum. Right se har doosra digit double, >9 toh -9, sum %10 == 0."""
    nums = [int(d) for d in digits]
    nums.reverse()
    total = 0
    for i, d in enumerate(nums):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0

def _normalize(text: str) -> tuple[str, list[int]]:
    """Copy of text without invisible chars + map from normalized index -> original index."""
    chars: list[str] = []
    index_map: list[int] = []
    for i, ch in enumerate(text):
        if ch in INVISIBLE_CHARS:
            continue
        chars.append(ch)
        index_map.append(i)
    return "".join(chars), index_map


NameDetector = Callable[[str], Iterable[tuple[int, int]]]


def _detected_people(text: str, detector: NameDetector):
    previous_end = 0
    for start, end in detector(text):
        if (type(start) is not int or type(end) is not int
                or not previous_end <= start < end <= len(text)):
            raise ValueError("Expected ordered, non-overlapping person offsets")
        yield start, end, "person_name"
        previous_end = end


def _redact_text(
    text: str, categories: frozenset[str] | None = None, name_detector: NameDetector | None = None,
    patterns: tuple = (),
) -> tuple[str, dict[str, int]]:
    """Returns (sanitized_text, counts). Match on normalized copy -> overlap drop -> redact original."""
    norm, index_map = _normalize(text)
    spans = []  # (start, end, category) in normalized coordinates
    if categories and not categories.isdisjoint(SECRET_CATEGORIES):
        spans.extend(secret_spans(norm, categories))
    if categories and "bank_account" in categories:
        spans.extend((*m.span("number"), "bank_account") for m in _ACCOUNT.finditer(norm))
    if categories and not categories.isdisjoint(DETAIL_CATEGORIES):
        spans.extend(detail_spans(norm, categories))
    spans.extend(contact_spans(norm, categories))
    for category, pattern in PATTERNS.items():
        if categories is not None and category not in categories:
            continue
        for m in pattern.finditer(norm):
            if category == "ip" and any(int(part) > 255 for part in m.group().split(".")):
                continue
            if category == "passport":
                # A single letter and seven digits also describes many order codes.
                prefix = norm[max(0, m.start() - 48):m.start()]
                if norm.strip() != m.group() and not re.search(
                    r"\bpassport(?:[ _-]*(?:no\.?|number|id))?[\s:#=\"'-]*$", prefix, re.I
                ):
                    continue
            if category == "card":
                digits = re.sub(r"[ -]", "", m.group())
                if not _luhn_valid(digits):
                    continue  # Luhn fail = card nahi hai
            if category == "pan" and not _pan_plausible(norm, m):
                continue
            spans.append((m.start(), m.end(), category))

    if categories and "person_name" in categories:
        spans.extend(_person_spans(norm) if name_detector is None else _detected_people(norm, name_detector))

    # overlap drop: pehle aaye (higher priority) jeette hain
    kept = []
    for start, end, cat in spans:
        # A short labelled ID can be the first group of a longer phone number.
        if cat == "phone":
            kept = [(s, e, k) for s, e, k in kept
                    if not (k in {"customer_id", "employee_id"} and start == s and e < end)]
        overlaps = any(s < end and start < e for s, e, _ in kept)
        if not overlaps:
            kept.append((start, end, cat))

    if patterns:
        kept = merge_custom(kept, list(custom_spans(norm, patterns)))

    # Build once from original offsets, even for many adjacent custom matches.
    counts: dict[str, int] = {}
    parts = []
    cursor = 0
    for start, end, cat in sorted(kept):
        o_start, o_end = index_map[start], index_map[end - 1] + 1
        parts.append(text[cursor:o_start])
        parts.append("[REDACTED_CUSTOM]" if cat == "custom" else REPLACEMENTS[cat])
        cursor = o_end
        counts[cat] = counts.get(cat, 0) + 1
    parts.append(text[cursor:])
    return "".join(parts), counts


def _normalized_fields(obj):
    if isinstance(obj, str):
        yield _normalize(obj)[0]
    elif isinstance(obj, dict):
        for key, value in obj.items():
            yield from _normalized_fields(key)
            yield from _normalized_fields(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _normalized_fields(value)


def _walk_and_redact(obj, counts, categories, name_detector=None, patterns=()):
    """Parsed dict/list mein recursively ghus ke har string field (keys + values) saaf karo."""
    if isinstance(obj, str):
        clean, c = _redact_text(obj, categories, name_detector, patterns)
        for k, v in c.items():
            counts[k] = counts.get(k, 0) + v
        return clean
    if isinstance(obj, dict):
        cleaned = {}
        for k, v in obj.items():
            clean_k = k
            if isinstance(k, str):
                clean_k, c_k = _redact_text(k, categories, name_detector, patterns)
                for cat, count in c_k.items():
                    counts[cat] = counts.get(cat, 0) + count
            if clean_k in cleaned:
                raise ValueError("PII redaction would merge JSON keys")
            category = None
            if isinstance(k, str) and isinstance(v, (str, int)) and not isinstance(v, bool):
                key = _normalize(k)[0].strip()
                value = _normalize(str(v))[0].strip()
                if not categories.isdisjoint(SECRET_CATEGORIES):
                    category = secret_field(key, value, categories)
                if not category and "bank_account" in categories and _ACCOUNT_KEY.fullmatch(key):
                    if _ACCOUNT_DIGITS.fullmatch(value):
                        category = "bank_account"
                if not category and not categories.isdisjoint(DETAIL_CATEGORIES):
                    category = detail_field(key, value, categories)
                if not category and "upi" in categories and "@" in value and upi_field(key, value):
                    category = "upi"
            if category:
                cleaned[clean_k] = REPLACEMENTS[category]
                counts[category] = counts.get(category, 0) + 1
            else:
                cleaned[clean_k] = _walk_and_redact(v, counts, categories, name_detector, patterns)
        return cleaned
    if isinstance(obj, list):
        return [_walk_and_redact(item, counts, categories, name_detector, patterns) for item in obj]
    if patterns and type(obj) in (float, int) and next(custom_spans(str(obj), patterns), None):
        counts["custom"] = counts.get("custom", 0) + 1
        return "[REDACTED_CUSTOM]"
    return obj  # numbers, bools, None as-is


class PIIScanner(Guardrail):
    name = "pii"

    def __init__(self, categories: list[str] | None = None, *, name_detector: NameDetector | None = None,
                 custom_patterns: list[str] | None = None):
        self.patterns = compile_patterns(custom_patterns)
        self.name_detector = name_detector
        self.categories = frozenset(PATTERNS if categories is None else categories)
        if name_detector is not None and ("person_name" not in self.categories or not callable(name_detector)):
            raise ValueError("A name detector requires person_name and a callable")
        if not self.categories or self.categories.difference(PATTERNS, OPTIONAL_CATEGORIES):
            raise ValueError("Expected one or more known PII categories")

    def _check(self, candidate: str, context: dict | None = None) -> GuardrailResult:
        ctx = context or {}
        parsed = ctx.get("parsed")
        counts: dict[str, int] = {}

        undeclared: dict[str, int] = {}
        if parsed is not None:
            detector = self.name_detector
            if isinstance(detector, IndicDetector):
                detector = detector.for_fields(_normalized_fields(parsed))
            cleaned = _walk_and_redact(parsed, counts, self.categories, detector, self.patterns)
            # Compare decoded fields when matching depends on field labels or
            # entity context. Serialized JSON may contain escapes and punctuation.
            contextual = bool(self.patterns) or not self.categories.isdisjoint(OPTIONAL_CATEGORIES)
            if contextual:
                body = extract_fenced_json(candidate) if ctx.get("fence_stripped") else None
                raw = json.loads(body[0] if body else candidate)
                if raw != parsed:
                    raw_counts = {}
                    _walk_and_redact(raw, raw_counts, self.categories, self.name_detector, self.patterns)
                    undeclared = {k: n - counts.get(k, 0) for k, n in raw_counts.items()
                                  if n > counts.get(k, 0)}
            # prose outside a stripped code fence is never shipped, but it is still scanned
            outside = ctx.get("outside_text")
            if outside:
                _, outside_counts = _redact_text(outside, self.categories, self.name_detector, self.patterns)
                for k, v in outside_counts.items():
                    counts[k] = counts.get(k, 0) + v
            if not contextual:
                _, raw_counts = _redact_text(candidate, self.categories, self.name_detector, self.patterns)
                undeclared = {k: n - counts.get(k, 0) for k, n in raw_counts.items()
                              if n > counts.get(k, 0)}
            transformed = json.dumps(cleaned) if counts or undeclared else None
        else:
            # fallback: raw text pe (schema ke bina standalone use)
            cleaned_text, counts = _redact_text(candidate, self.categories, self.name_detector, self.patterns)
            transformed = cleaned_text if counts else None

        return GuardrailResult(
            guardrail=self.name,
            passed=True,  # PII milna failure nahi, modify case hai
            transformed_output=transformed,
            # sirf counts, values kabhi nahi
            metadata={"found": counts, **({"undeclared": undeclared} if undeclared else {})},
        )
