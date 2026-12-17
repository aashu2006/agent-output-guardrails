"""Local, label-aware matching for birth dates, addresses and customer or employee IDs."""

import re
from collections.abc import Iterator
from datetime import date

_ID_LABELS = {
    "customer_id": r"(?:customer|cust|client)[ _-]?(?:id|number|no\.?)",
    "employee_id": r"(?:employee|emp|staff)[ _-]?(?:id|number|no\.?)",
}
DETAIL_CATEGORIES = ("dob", "address", *_ID_LABELS)
_DOB = r"(?:d\.?o\.?b\.?|date[ _-]?of[ _-]?birth|birth[ _-]?date|birthday)"
_ADDRESS = r"(?:(?:home|residential|street|mailing|shipping|delivery|postal)[ _-]?)?address"
_FIELDS = {"dob": re.compile(_DOB, re.I), "address": re.compile(_ADDRESS, re.I)}
_FIELDS.update({key: re.compile(label, re.I) for key, label in _ID_LABELS.items()})
_SEPARATOR = r"""(?!\w)["']?[ \t]*(?:is\b[ \t]*)?[:=-]?[ \t]*["']?[ \t]*"""
_BIRTH_LABEL = re.compile(rf"\b(?:{_DOB}|born[ \t]+on){_SEPARATOR}(?:on[ \t]+)?", re.I)
# A bare "address" can also be a verb. Require a field separator in that case.
_ADDRESS_LABEL = re.compile(
    rf"""\b(?:(?!address\b){_ADDRESS}|address(?=["']?[ \t]*(?:[:=-]|is\b))"""
    rf"|lives?[ \t]+at|resides?[ \t]+at){_SEPARATOR}(?:\r?\n[ \t]*)?", re.I,
)

_MONTHS = ("january", "february", "march", "april", "may", "june",
           "july", "august", "september", "october", "november", "december")
_MONTH_NUM = {form: i for i, month in enumerate(_MONTHS, 1) for form in (month, month[:3])}
_MONTH_NUM["sept"] = 9
_END = r"(?!\w|[-/.]\d)"
_NUMERIC = re.compile(
    r"(?P<first>[0-9]{4}|[0-9]{1,2})(?P<sep>[-/.])(?P<middle>[0-9]{1,2})"
    r"(?P=sep)(?P<last>[0-9]{4}|[0-9]{1,2})" + _END
)
_DAY = r"(?P<day>[0-9]{1,2})(?:st|nd|rd|th)?"
_MONTH = r"(?P<month>[a-z]{3,9})"
_YEAR = r"(?P<year>[0-9]{4})"
_WRITTEN = (
    re.compile(rf"{_DAY}[ -]{_MONTH}[ ,\t-]+{_YEAR}{_END}", re.I),
    re.compile(rf"{_MONTH}[ \t]+{_DAY}[ ,\t]+{_YEAR}{_END}", re.I),
)


def _birth_end(text: str, start: int) -> int | None:
    match = _NUMERIC.match(text, start)
    if match:
        first, middle, last = match.group("first", "middle", "last")
        if len(first) == 4 and len(last) <= 2:
            year, month, day = int(first), int(middle), int(last)
        elif len(last) == 4 and len(first) <= 2:
            day, month, year = int(first), int(middle), int(last)
            if month > 12:  # Also accept unambiguous US dates.
                day, month = month, day
        else:
            return None
    else:
        match = _WRITTEN[0].match(text, start) or _WRITTEN[1].match(text, start)
        if not match:
            return None
        month = _MONTH_NUM.get(match["month"].lower(), 0)
        day, year = int(match["day"]), int(match["year"])
    try:
        if date(year, month, day) <= date.today():
            return match.end()
    except ValueError:
        pass
    return None


# Require a building number plus a unit marker or a street/locality marker.
# Bound the scan and stop before the next sentence or a neighbouring field.
_UNIT = r"(?:flat|apartment|apt|unit|house|plot|villa|block)"
_START = re.compile(
    rf"(?:(?P<unit>{_UNIT})[ \t]+(?:no\.?[ \t]*)?)?#?[A-Z]?-?\d{{1,6}}[A-Z]?"
    r"(?:[-/]\w{1,6})?(?=[ ,\t])", re.I,
)
_STREET = re.compile(
    r"\b(?:road|rd|street|st|lane|ln|avenue|ave|drive|dr|boulevard|blvd|way|"
    r"marg|nagar|colony|layout|sector|chowk|society|apartments|heights)\b", re.I,
)
_STOP = re.compile(
    r"""[;|\r\n!?<>"{}\[\]@:=`]|\.(?![\w,])|(?<![\w.+-])[\w.+-]+@"""
    r"|\b[\w-]+[ \t]*[:=]|(?<!\w)\+?\d{9,}\b"
    r"|\b(?:and|but|please|call|contact|email|phone|mobile|dob|born|date of birth|"
    r"password|otp|bank account|customer|employee|staff|client|is|was|for|from|until|on|since|to)\b", re.I,
)


# A city/state line ending in a postal code is strong evidence that the
# address continues. Do not consume arbitrary lines after the address.
_CITY_LINE = re.compile(
    r"\r?\n[ \t]*(?P<city>[^\W\d_]+(?:[ ,.-]{1,3}[^\W\d_]+){0,7})"
    r"[ ,\t-]+[0-9]{5,6}(?:-[0-9]{4})?(?=[ \t]*(?:[.;\r\n]|$))"
)


_STREET_LINE = re.compile(r"\r?\n[ \t]*(?P<street>[^\r\n]{2,80})(?=\r?\n)")


def _address_end(text: str, start: int) -> int | None:
    number = _START.match(text, start)
    if not number:
        return None
    stop = _STOP.search(text, number.end(), start + 256)
    if not stop and len(text) - start > 256:
        return None
    value = text[start:stop.start() if stop else None].rstrip(" ,\t")
    if not re.search(r"[^\W\d_]{2}", value[number.end() - start:]):
        return None
    if not number["unit"] and not _STREET.search(value):
        return None
    if stop and stop.group() in ("\r", "\n") and not re.search(r"\d{5,6}$", value):
        offset = stop.start()
        street = _STREET_LINE.match(text, offset, start + 256)
        if street and _STREET.search(street["street"]) and not _STOP.search(street["street"]):
            offset = street.end()
        city = _CITY_LINE.match(text, offset, start + 256)
        if city and not _STOP.search(city["city"]) and not re.search(
            r"\b(?:order|reference|invoice|ticket|code|id)\b", city["city"], re.I
        ):
            return city.end()
    return start + len(value)


_ID_VALUE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{1,62}[A-Za-z0-9](?![\w@/-]|\.\w)")
_ID_DATE = re.compile(r"(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}-\d{1,2}-\d{4})")


def _id_end(text: str, start: int) -> int | None:
    match = _ID_VALUE.match(text, start)
    if not match or not any(c.isdigit() for c in match.group()) or _ID_DATE.fullmatch(match.group()):
        return None
    return match.end()


_MATCHERS = {"dob": (_BIRTH_LABEL, _birth_end), "address": (_ADDRESS_LABEL, _address_end)}


_MATCHERS.update({
    key: (re.compile(rf"\b{label}{_SEPARATOR}(?:#[ \t]*)?", re.I), _id_end)
    for key, label in _ID_LABELS.items()
})


def detail_spans(text: str, categories: frozenset[str]) -> Iterator[tuple[int, int, str]]:
    for category, (label, match_end) in _MATCHERS.items():
        if category in categories:
            for match in label.finditer(text):
                end = match_end(text, match.end())
                if end:
                    yield match.end(), end, category


def detail_field(key: str, value: str, categories: frozenset[str]) -> str | None:
    for category, pattern in _FIELDS.items():
        if category in categories and pattern.fullmatch(key) and _MATCHERS[category][1](value, 0):
            return category
    return None
