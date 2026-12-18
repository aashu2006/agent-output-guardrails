"""Give the optional English NER model a second view of short contact phrases.

Only a complete PERSON prediction can add a span. Offsets always refer to the
original phrase, even when transliteration changes its length.
"""

import re
from collections.abc import Iterator
from importlib.util import find_spec

TRANSLITERATION_AVAILABLE = find_spec("anyascii") is not None
_INDIC = re.compile(r"[\u0900-\u0dff]")
# Limit the second pass to contact labels, subjects of specific verbs and
# phrases before a postposition. Each candidate still needs a PERSON span.
_LABEL = re.compile(
    r"\b(?:(?:full[ _-]?name|customer[ _-]?name|name|naam|नाम|નામ|நாமம்|பெயர்|ಹೆಸರು|పేరు|নাম)"
    r"[ \t]*(?:is\b|[:=])|(?:contact|call|ask|reach|(?:talk|spoke)[ \t]+(?:to|with))[ \t]+)", re.I,
)
_BOUNDARY = re.compile(r"[.!?;,:\n।]")
_PARTICLE = re.compile(r"(?<!\s)[ \t]+(?:ka|ki|ke|ko|ne|se|का|की|के|को|ने|से|ને|એ|નો|ની|ಗೆ|ను|తో|কে)(?=\s|[.,!?।]|$)", re.I)
_END = re.compile(r"[ \t]+(?:at|on|for|today|about|and|from|is|by|via|please|this (?:morning|afternoon|evening))\b", re.I)
_SUBJECT = re.compile(r"(?:^|[.!?\n])[ \t]*([A-Z][a-z]+)[ \t]+(?:needs|sent|called|requested|confirmed|approved|signed)\b")
_HUMAN_ACTION = re.compile(r"\s+(?:se\s+baat|ko\s+(?:message|call)|से\s+बात|को\s+कॉल)\b", re.I)
_NON_NAMES = frozenset((
    "support customer service team help desk payment order refund delivery bank account "
    "email phone admin dispatch system unavailable billing sales accounts operations reception office "
    "hr manager marketing logistics shipping finance returns security helpdesk courier "
    "unknown none pending document password later tomorrow soon ग्राहक सेवा केंद्र केन्द्र"
).split())


# These hints can request an extra NER opinion in a contact context. They
# never add a span directly or suppress a prediction in the original text.
_GIVEN_NAMES = frozenset("""
    aaditya aarav aarti abhay abhishek aditi aditya ajay akash akshay alok aman amit
    anand ananya anil anita anjali ankita arjun arun asha ashish ayush deepa deepak
    dev diya farah gaurav gita iman irfan isha ishita jai kabir karan kavita kiran
    krishna lakshmi manish meera mohan neha nisha nikhil parth pooja pranav preeti
    priya rahul raj rajesh ramesh ravi ritu rohan rohit sachin sahil sameer sanjay
    sanya sara simran sneha sonal sumit sunil tanmay tarun varun vijay vikram yash
""".split())
_PLACES = frozenset("""
    ahmedabad bangalore bengaluru bhopal chennai delhi gurgaon gurugram hyderabad
    india indore jaipur kochi kolkata lucknow mumbai nagpur noida patna pune surat
""".split())


def _confirmed(model, candidate: str, prompts: list[str], *, check_place: bool) -> bool:
    if check_place:
        prompts.insert(0, candidate)
    docs = model.pipe(prompts) if hasattr(model, "pipe") else map(model, prompts)
    for prompt, doc in zip(prompts, docs, strict=True):
        if prompt == candidate:
            if any(e.label_ == "GPE" and e.text == candidate for e in doc.ents):
                return False
        elif any(e.label_ == "PERSON" and e.text == candidate for e in doc.ents):
            return True
    return False


def _phrases(text: str) -> Iterator[tuple[int, int, bool]]:
    for intro in re.finditer(r"\bthis is ([a-z]+)(?=[.!?,]|$)", text, re.I):
        if intro[1].casefold() in _GIVEN_NAMES:
            yield intro.start(1), intro.end(1), True
    for subject in _SUBJECT.finditer(text):
        yield subject.start(1), subject.end(1), True
    for label in _LABEL.finditer(text):
        start = label.end()
        end = min(len(text), start + 100)
        stop = _BOUNDARY.search(text, start, end)
        if stop:
            end = stop.start()
        tail = _END.search(text, start, end)
        yield start, tail.start() if tail else end, True
    for particle in _PARTICLE.finditer(text):
        start = max(0, particle.start() - 100)
        for boundary in _BOUNDARY.finditer(text, start, particle.start()):
            start = boundary.end()
        if not start or text[start - 1].isspace() or _BOUNDARY.match(text, start - 1):
            yield start, particle.start(), bool(_HUMAN_ACTION.match(text, particle.start()))


def contextual_people(text: str, model, known: set[tuple[int, int]]) -> Iterator[tuple[int, int]]:
    seen = set()
    for start, end, labelled in _phrases(text):
        raw = text[start:end]
        phrase = raw.strip()
        start += len(raw) - len(raw.lstrip())
        end = start + len(phrase)
        # "Call karo" is an instruction in Hinglish, not a contact label.
        if phrase in {"karo", "karna", "kijiye", "kar", "karein"}:
            continue
        if (start, end) in known or (start, end) in seen:
            continue
        words = phrase.split()
        if not 1 <= len(words) <= 4 or len(phrase) >= 100:
            continue
        # A postposition alone is weak evidence for an unfamiliar single token.
        if len(words) == 1 and not labelled and phrase.casefold() not in _GIVEN_NAMES:
            continue
        indic = _INDIC.search(phrase)
        if indic and any(word in _NON_NAMES for word in words):
            continue
        if indic:
            if not TRANSLITERATION_AVAILABLE:
                continue
            from anyascii import anyascii

            words = [anyascii(word) for word in words]
        if any(not word.isalpha() or word.lower() in _NON_NAMES for word in words):
            continue
        seen.add((start, end))
        candidate = " ".join(word.title() for word in words)
        single = len(words) == 1
        key = candidate.casefold()
        if single and key in _PLACES:
            continue
        prompts = [f"My name is {candidate}."]
        if single:
            prompts.append(f"My colleague {candidate} called.")
        if labelled and not indic and phrase[0].isupper():
            if single:
                prompts.append(f"My friend {candidate} said hello.")
            else:
                prompts.append(f"The customer, {candidate}, called us.")
        if words[0].casefold() in _GIVEN_NAMES:
            prompts.extend([f"Dr. {candidate} is available.", f"Dr. {candidate} replied to the email."])
        if not single:
            prompts.append(f"My colleague {candidate} called.")
            if labelled:
                prompts.append(f"Agent {candidate} replied.")
        if _confirmed(model, candidate, prompts,
                      check_place=not indic and key not in _GIVEN_NAMES):
            yield start, end


def _payer(text: str, model, entities) -> tuple[int, int] | None:
    """Require multiple PERSON predictions before extending a payment subject."""
    subject, verb, amount = text[:100].partition(" paid ")
    if not verb or len(amount) < 2 or amount[0] not in "$₹€£" or not amount[1].isdigit():
        return None
    words = subject.split(" ")
    if len(words) != 2 or any(not w.isalpha() or not w.istitle() or w.lower() in _NON_NAMES
                              for w in words):
        return None
    # Never replace an organization/place prediction or a longer original span.
    for ent in entities:
        if ent.start_char >= len(subject):
            continue
        if ent.label_ != "PERSON" or ent.end_char > len(subject) or ent.text == subject:
            return None
    # Titles alone can turn companies into people. Also require a PERSON in
    # a neutral sentence, allowing a surname-only prediction there.
    neutral = model(f"My colleague {subject} called.")
    if not any(e.label_ == "PERSON" and e.text in (words[1], subject) for e in neutral.ents):
        return None
    if all(any(e.label_ == "PERSON" and e.text == subject
               for e in model(f"{title} {subject} arrived.").ents) for title in ("Ms.", "Mr.")):
        return (0, len(subject))
    return None


def person_offsets(text: str, model) -> list[tuple[int, int]]:
    people = []
    mixed = _PARTICLE.search(text) is not None
    entities = model(text).ents
    for ent in entities:
        if ent.label_ != "PERSON":
            continue
        if ent.text.casefold() in _PLACES and re.search(r"\bname\s*[:=]\s*$", text[max(0, ent.start_char - 24):ent.start_char], re.I):
            continue
        words = ent.text.split()
        if not words or all(word.lower() in _NON_NAMES for word in words):
            continue
        # The English model can tag an entire Hindi clause or an ending
        # auxiliary as a name. Restrict this filter to code-switched context.
        if re.fullmatch(r"(?:(?:kal|aaj)\s+(?:hua|hui|hai)|ho\s+(?:gaya|gayi))", ent.text, re.I):
            continue
        if mixed and re.fullmatch(r"(?:bill|payment|order|parcel|refund)\s+(?:aaya|aayi|gaya|gayi)", ent.text, re.I):
            continue
        if mixed and (_PARTICLE.search(ent.text) and _INDIC.search(ent.text)
                      or words[-1] in {"hua", "hui", "hai", "hain", "ki", "karo", "lo", "do", "bhejo"}):
            continue
        people.append((ent.start_char, ent.end_char))
    extra = list(contextual_people(text, model, set(people)))
    payer = _payer(text, model, entities)
    if payer and payer not in extra:
        extra.append(payer)
    # A full-name prediction supersedes a surname within it.
    return extra + [(a, b) for a, b in people if not any(x <= a and b <= y for x, y in extra)]
