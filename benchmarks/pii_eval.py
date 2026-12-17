"""Synthetic single-target evaluation. Only aggregate counts leave the runner."""
from collections import Counter
from importlib.util import find_spec

from agent_output_guardrails.checks.pii import PIIScanner, REPLACEMENTS
from benchmarks.secret_cases import CONTROLS, POSITIVES

# Surrounding text is part of the assertion. Partial masks count as both a
# missed target and a wrong prediction. Each control is tested for every label.
CASES = [
    *POSITIVES,
    ("gstin", "Tax ID {}.", "07XYZPA1234B2Z3"),
    ("ifsc", "IFSC: {}", "ABCD0002345"),
    ("driving_licence", "Licence: {}", "MH-12-2020-0123456"),
    ("passport", "Passport number: {}", "A0000109"),
    ("card", "Payment {}.", "5555-5555-5555-4444"),
    ("aadhaar", "Aadhaar: {}", "4567 8901 2345"),
    ("pan", "Tax ID {}.", "xyzpa1234b"),
    ("bank_account", "A/C no. {}", "00012345678"),
    ("employee_id", "Employee ID: {}", "E0098"),
    ("customer_id", "Cust no. {}", "04209"),
    ("upi", "Pay {} now", "demo.92@ptaxis"),
    ("upi", "VPA: {}", "trial@custombank"),
    ("gstin", "GST {}", "29ABCDE1234F1Z9"),
    ("ifsc", "Branch {}", "TEST0AB1234"),
    ("driving_licence", "DL {}", "KA 05 2016 7654321"),
    ("passport", "Passport no: {}", "Z7654321"),
    ("card", "Card {} today", "4111 1111 1111 1111"),
    ("aadhaar", "ID {}.", "2345-6789-0123"),
    ("pan", "PAN: {}", "ABCPD6789E"),
    ("email", "Reach {}.", "demo+trial@example.org"),
    ("email", "Reach {}.", "tester [at] example [dot] net"),
    ("phone", "Tel {}.", "+44 20 7946 0958"),
    ("phone", "Call {}!", "+91 87654 32109"),
    ("ip", "Host {}.", "192.0.2.41"),
    ("ip", "Host [{}]:80", "2001:db8::b"),
    ("bank_account", "Acct: {}", "0034 5678 9001"),
    ("employee_id", "Staff number #{}", "A-9021"),
    ("customer_id", "Client ID: {}", "C_624"),
    ("dob", "Birthday is on {}.", "4 Jan 2000"),
    ("dob", "Birth date: {}", "2004-02-29"),
    ("address", "Address:\n{}\nOrder 78341", "17 Lake Lane\nKochi 682001"),
    ("address", "Shipping address: {}.", "Flat 5, Lotus Heights\nPark Road\nPune 411001"),
    ("address", "Home address: {}", "8 Hill Street\r\nNew Delhi, DL 110001"),
    ("person_name", "Name: {}", "Rahul"),
    ("person_name", "Name: {}", "Ananya"),
    ("person_name", "Call {} today.", "Neha"),
    ("person_name", "नाम: {}", "आशा राव"),
    ("person_name", "নাম: {}", "রাহুল দাস"),
    ("person_name", "பெயர்: {}", "மீனா குமார்"),
    ("person_name", "નામ: {}", "કિરણ શાહ"),
    ("person_name", "Name: {}", "ਗੁਰਪ੍ਰੀਤ ਸਿੰਘ"),
    ("person_name", "Contact {}.", "Kavita Joshi"),
]
CLEAN = [
    *CONTROLS, "Host 999.42.88.1", "Version 1.2.3.4.5", "Order: Z7654321",
    "Call Customer Service today.", "Name: Support", "Name: London", "Name: Pending",
    "नाम: सेवा", "Contact Help Desk.", "Birthday is on 29 Feb 2001.",
    "Address: 14 pending orders", "Please address 12 issues.", "Employee ID required",
    "Client ID: 2020-01-01", "PIN code directory", "Use 4111111111111112 as a test.",
    "Tax year 2024", "2.718281828", "sales2024q", "Pay by UPI", "Bank account closed",
]


def evaluate(category, cases=CASES, controls=CLEAN):
    scanner = PIIScanner([category])
    counts = Counter()
    for label, template, value in cases:
        if label != category:
            continue
        # Also exercise invisible-character insertions in structured identifiers.
        variants = [value]
        if category != "person_name" and len(value) > 1:
            variants.append(value[:1] + "\u200b" + value[1:])
        for variant in variants:
            result = scanner.check(template.format(variant))
            if result.error:
                raise RuntimeError(f"{category} scanner failed")
            exact = result.transformed_output == template.format(REPLACEMENTS[label])
            counts["tp" if exact else "fn"] += 1
            counts["fp"] += int(not exact and result.transformed_output is not None)
    for text in controls:
        result = scanner.check(text)
        if result.error:
            raise RuntimeError(f"{category} scanner failed")
        counts["fp" if result.transformed_output is not None else "tn"] += 1
    return counts


def ratio(n, total):
    return f"{n / total:.1%}" if total else "n/a"


if __name__ == "__main__":
    print(f"{len(CLEAN)} controls per category")
    if not find_spec("anyascii"):
        print("AnyAscii unavailable, transliteration disabled")
    print("Category | TP | FP | FN | Precision | Recall")
    for category in sorted(REPLACEMENTS):
        if category == "person_name" and not find_spec("en_core_web_sm"):
            print("person_name skipped (model unavailable)")
            continue
        counts = evaluate(category)
        tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
        print(category, tp, fp, fn, ratio(tp, tp + fp), ratio(tp, tp + fn), sep=" | ")
