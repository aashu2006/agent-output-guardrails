"""Optional context filter for predicted PERSON spans. Never adds a name."""
import re

# Only a complete field or an isolated short business phrase qualifies.
_LABEL = re.compile(r"(?:the )?(?:registered )?(?:company|organi[sz]ation|employer|business)"
                    r"(?: name)?(?:\s*[:=]| is)\s*([\w&-]+)[.!]?", re.I)
_SUFFIX = r"(?:pvt\.?[ \t]+ltd|private limited|limited|ltd|llp|inc|corp)"
_SECTOR = (
    r"(?:bank|finance|insurance|capital|logistics|retail|technologies|software|industries|"
    r"electronics|motors|textiles|foods|travels|services|enterprises|trading|pharmaceuticals)"
)
_BUSINESS = re.compile(
    rf"\b[\w&-]+[ \t]+(?:(?:{_SECTOR}[ \t]+)?{_SUFFIX}|{_SECTOR})\b", re.I
)
_CUE = re.compile(r"\b(?:company|employer|merchant|business|organi[sz]ation|payment processor|legal entity)"
                  r"(?: name)?\s*(?:[:=]|is\b)\s*$"
                  r"|\b(?:supplier is|vendor is|partnered with|via|from|contact|works for)\s+$", re.I)
_LEGAL = re.compile(rf"[ \t]{_SUFFIX}$", re.I)


def filter_organizations(text, spans):
    if not spans:
        return spans
    intervals = []
    label = _LABEL.fullmatch(text)
    if label:
        intervals.append(label.span(1))
    for match in _BUSINESS.finditer(text):
        if _LEGAL.search(match[0]) or _CUE.search(text[max(0, match.start()-48):match.start()]):
            intervals.append(match.span())
    # Both lists are in source order. A partial overlap must retain the person.
    kept = []
    index = 0
    for start, end in spans:
        while index < len(intervals) and intervals[index][1] <= start:
            index += 1
        if index == len(intervals) or start < intervals[index][0] or end > intervals[index][1]:
            kept.append((start, end))
    return kept
