"""Additional formats for the existing ip, phone and upi categories."""

import re
from collections.abc import Iterator
from ipaddress import IPv6Address

# Match whole tokens first. A valid suffix inside a malformed literal is not an IP.
_IPV6 = re.compile(r"(?<![\w:.])[a-f0-9:.]{2,46}(?![\w:]|\.\w)", re.I)
# Explicit international prefix. Keeping the token bounded avoids swallowing
# adjacent prose, and the trailing check rejects prefixes of longer digit runs.
_INTERNATIONAL = re.compile(
    r"(?<![\w.+-])\+[1-9](?:[ .\u00a0-]?(?:[0-9]|\([0-9]{1,5}\))){4,14}"
    r"(?![\w@]|[ .\u00a0-]?\d|[ .\u00a0-]?\(\d)", re.ASCII,
)
_VPA_LABEL = r"(?:upi(?:[ _-]?id)?|vpa|virtual[ _-]payment[ _-]address)"
_VPA_VALUE = r"[\w.-]{2,64}@[a-z][a-z0-9]{1,31}"
_VPA = re.compile(
    rf"""\b{_VPA_LABEL}\b["']?[ \t]*(?:is\b[ \t]*)?[:=]?[ \t]*["']?"""
    rf"(?P<id>{_VPA_VALUE})(?![\w-]|\.\w)", re.I,
)


def upi_field(key: str, value: str) -> bool:
    return bool(re.fullmatch(_VPA_LABEL, key, re.I) and re.fullmatch(_VPA_VALUE, value, re.I))


def contact_spans(text: str, categories: frozenset[str] | None) -> Iterator[tuple[int, int, str]]:
    if (categories is None or "upi" in categories) and "@" in text:
        for match in _VPA.finditer(text):
            yield match.start("id"), match.end("id"), "upi"

    if (categories is None or "ip" in categories) and text.count(":") >= 2:
        for match in _IPV6.finditer(text):
            literal = match.group().removesuffix(".")
            if literal.count(":") < 2:
                continue
            # A bare double colon is usually punctuation outside an IP field.
            if literal == "::" and not re.search(
                r"(?:\[|\b(?:ip|ipv6|host|address)\s*[:=]?\s*)$", text[max(0, match.start()-24):match.start()], re.I
            ):
                continue
            try:
                IPv6Address(literal)
            except ValueError:
                continue
            yield match.start(), match.start() + len(literal), "ip"

    if (categories is None or "phone" in categories) and "+" in text:
        for match in _INTERNATIONAL.finditer(text):
            value = match.group()
            if 8 <= sum(c.isdigit() for c in value) <= 15 and value[-1].isdigit():
                yield match.start(), match.end(), "phone"
