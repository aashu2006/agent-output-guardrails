"""Opt-in feedback. The writer only accepts the five form answers."""
import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen

LOCAL_FILE = Path(__file__).resolve().parents[2] / ".private" / "feedback.csv"
HEADER = ("UTC", "Experience", "What worked or didn't", "Feature requests", "SDK interest", "Contact")
RATINGS = ("Good", "Mixed", "Poor")
INTEREST = ("Yes", "Maybe", "No")


def save_feedback(sheet, rating, comments, requests, interest, contact):
    if rating not in RATINGS or interest not in (*INTEREST, None):
        raise ValueError("Invalid selection")
    row = [datetime.now(timezone.utc).isoformat(), rating, comments.strip(),
           requests.strip(), interest or "", contact.strip()]
    if sheet is not None:
        url, secret = sheet["url"], sheet["secret"]
        if not re.fullmatch(r"https://script[.]google[.]com/macros/s/[a-zA-Z0-9_-]+/exec", url) or len(secret) < 32:
            raise ValueError("Invalid feedback configuration")
        payload = json.dumps({"secret": secret, "answers": row[1:]}).encode()
        request = Request(url, data=payload, headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=10) as response:
            if json.loads(response.read(1024)) != {"ok": True}:
                raise ValueError("Feedback was not confirmed")
        return

    # Only append to an explicitly provisioned file. Avoid spreadsheet formulas.
    with LOCAL_FILE.open("a+", newline="", encoding="utf-8") as file:
        file.seek(0)
        if next(csv.reader(file), []) != list(HEADER):
            raise ValueError("Unexpected feedback file")
        file.seek(0, 2)
        csv.writer(file).writerow("'" + v if v.startswith(("=", "+", "-", "@")) else v for v in row)
