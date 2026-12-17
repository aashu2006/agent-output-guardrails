"""Give the optional English NER model a second view of short contact phrases.

Only a complete PERSON prediction can add a span. Offsets always refer to the
original phrase, even when transliteration changes its length.
"""

import re
from collections.abc import Iterator
from importlib.util import find_spec

TRANSLITERATION_AVAILABLE = find_spec("anyascii") is not None
_INDIC = re.compile(r"[\u0900-\u0dff]")
# Limit the second pass to a short phrase after an explicit prompt or before
# a postposition. Avoid treating every pair of capitalized words as a name.
_LABEL = re.compile(
    r"\b(?:(?:full[ _-]?name|customer[ _-]?name|name|naam|नाम|નામ|நாமம்|பெயர்|ಹೆಸರು|పేరు|নাম)"
    r"[ \t]*(?:is\b|[:=])|(?:contact|call|ask|reach)[ \t]+)", re.I,
)
_BOUNDARY = re.compile(r"[.!?;,:\n।]")
_PARTICLE = re.compile(r"(?<!\s)[ \t]+(?:ka|ki|ke|ko|ne|se|का|की|के|को|ने|से|ને|એ|નો|ની|ಗೆ|ను|తో|কে)(?=\s|[.,!?।]|$)", re.I)
_END = re.compile(r"[ \t]+(?:at|on|for|today|about|and|from|is|by|via|please)\b", re.I)
_NON_NAMES = frozenset("support customer service team help desk payment order refund delivery bank account".split())


def _phrases(text: str) -> Iterator[tuple[int, int]]:
    for label in _LABEL.finditer(text):
        start = label.end()
        end = min(len(text), start + 100)
        stop = _BOUNDARY.search(text, start, end)
        if stop:
            end = stop.start()
        tail = _END.search(text, start, end)
        yield start, tail.start() if tail else end
    for particle in _PARTICLE.finditer(text):
        start = max(0, particle.start() - 100)
        for boundary in _BOUNDARY.finditer(text, start, particle.start()):
            start = boundary.end()
        if not start or text[start - 1].isspace() or _BOUNDARY.match(text, start - 1):
            yield start, particle.start()


def contextual_people(text: str, model, known: set[tuple[int, int]]) -> Iterator[tuple[int, int]]:
    seen = set()
    for start, end in _phrases(text):
        raw = text[start:end]
        phrase = raw.strip()
        start += len(raw) - len(raw.lstrip())
        end = start + len(phrase)
        if (start, end) in known or (start, end) in seen:
            continue
        words = phrase.split()
        if not 2 <= len(words) <= 4 or len(phrase) >= 100:
            continue
        if _INDIC.search(phrase):
            if not TRANSLITERATION_AVAILABLE:
                continue
            from anyascii import anyascii

            words = [anyascii(word) for word in words]
        if any(not word.isalpha() or word.lower() in _NON_NAMES for word in words):
            continue
        seen.add((start, end))
        candidate = " ".join(word.title() for word in words)
        probe = model(f"My name is {candidate}.")
        if any(ent.label_ == "PERSON" and ent.text == candidate for ent in probe.ents):
            yield start, end


def person_offsets(text: str, model) -> list[tuple[int, int]]:
    people = []
    mixed = _PARTICLE.search(text) is not None
    for ent in model(text).ents:
        if ent.label_ != "PERSON":
            continue
        words = ent.text.split()
        if not words or all(word.lower() in _NON_NAMES for word in words):
            continue
        # The English model can tag an entire Hindi clause or an ending
        # auxiliary as a name. Restrict this filter to code-switched context.
        if mixed and (_PARTICLE.search(ent.text) and _INDIC.search(ent.text)
                      or words[-1] in {"hua", "hui", "hai", "hain", "ki", "karo"}):
            continue
        people.append((ent.start_char, ent.end_char))
    extra = list(contextual_people(text, model, set(people)))
    # A full-name prediction supersedes a surname within it.
    return extra + [(a, b) for a, b in people if not any(x <= a and b <= y for x, y in extra)]
