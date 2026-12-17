"""Score unseen synthetic names separately from hand-written given-name hints."""
from benchmarks.contact_bench import adapter, score

GROUPS = {
    "full": [
        ("Please contact {} today.", "Amrita Banerjee"), ("I spoke to {}.", "Tejas Patil"),
        ("{} called yesterday.", "Dhruv Agarwal"), ("Name: {}", "Swati Bansal"),
        ("Your agent is {}.", "Zubin Patel"), ("Ask {} for help.", "Shreya Ghosh"),
        ("{} signed the receipt.", "Fatima Ali"), ("Reach {} by phone.", "Chandan Reddy"),
    ],
    "single": [
        ("Name: {}", "Madhav"), ("Call {}.", "Ayesha"), ("Ask {} about delivery.", "Gauri"),
        ("Contact {}.", "Rakesh"), ("{} confirmed the order.", "Bhavna"),
        ("Reach {} today.", "Nitin"), ("Name: {}", "Tanya"), ("{} called today.", "Rajat"),
    ],
    "hinglish": [
        ("{} ka order hai.", "Avni Shah"), ("{} ko message karo.", "Suresh"),
        ("{} ki booking hai.", "Harpreet Kaur"), ("{} se baat hui.", "Siddharth"),
        ("{} ne parcel liya.", "Ayesha Khan"), ("{} se baat karo.", "Ragini"),
        ("{} ko call karo.", "Mohit"), ("{} ka bill aaya.", "Ishaan Sen"),
    ],
    "indic": [
        ("नाम: {}", "रचना सिंह"), ("{} से बात करो।", "अशोक गुप्ता"),
        ("નામ: {}", "દીપ્તિ પટેલ"), ("নাম: {}", "সায়ন দত্ত"),
        ("ಹೆಸರು: {}", "ಲತಾ ರಾವ್"), ("பெயர்: {}", "அருண் குமார்"),
        ("పేరు: {}", "సురేష్ రెడ్డి"), ("नाम: {}", "किरण वर्मा"),
    ],
}
CONTROLS = [
    "Name: Singapore", "Contact Legal.", "Ask the driver.", "Please call back.",
    "Call our hotline.", "Name: South Zone", "Contact Customer Care.", "Contact Payments.",
    "This is urgent.", "Please call on Monday.", "Your subscription is active.", "No refund yet.",
    "Name: Blue Dart", "Your parcel was delayed.", "Call the branch.", "Order complete.",
    "Payment ho gayi.", "Order kal aaya.", "यह एक संदेश है।", "नाम: डिलीवरी सेवा",
    "Delivery ke liye call karo.", "Please contact us.", "Go to Settings.", "Refund processed.",
]


def rows():
    for group, items in GROUPS.items():
        for template, target in items:
            yield group, template.format(target), template.format("{}")
    for text in CONTROLS:
        yield "clean", text, text


if __name__ == "__main__":
    import json
    from agent_output_guardrails.checks.name_context import TRANSLITERATION_AVAILABLE

    if not TRANSLITERATION_AVAILABLE:
        raise SystemExit("Install the ner extra to measure Indic coverage.")
    redact = adapter("sdk", True)
    samples = list(rows())
    print(json.dumps(score(samples, [redact(text) for _, text, _ in samples])))
