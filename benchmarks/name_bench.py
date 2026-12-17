"""Small synthetic regression probe. Results are specific to these examples."""
from statistics import median, quantiles
from time import perf_counter

from agent_output_guardrails import GuardrailEngine, PolicyConfig
from agent_output_guardrails.checks.pii import _person_spans

CONTACT = "You can reach Priya Sharma at priya.sharma@example.com or call her on +91 98765 43210."
CASES = {
    "English": [
        (CONTACT, "Priya Sharma"), ("Mohan Sharma spent 20$ on Saridon.", "Mohan Sharma"),
        ("Ravi Kumar filed a complaint.", "Ravi Kumar"), ("Asha Rao called.", "Asha Rao"),
        ("Contact A. R. Rahman today.", "A. R. Rahman"), ("Tell Fatima Khan.", "Fatima Khan"),
        ("The caller was Harpreet Singh.", "Harpreet Singh"), ("Ask Nisha Iyer.", "Nisha Iyer"),
        ("Please contact amit patel.", "amit patel"), ("Call Rahul.", "Rahul"),
    ],
    "Hinglish": [
        ("Rahul ka order cancel hua.", "Rahul"), ("Priya Sharma ko call karo.", "Priya Sharma"),
        ("Mohan Sharma ne payment ki.", "Mohan Sharma"), ("Asha Rao se baat karo.", "Asha Rao"),
        ("Ravi Kumar ka refund pending hai.", "Ravi Kumar"),
    ],
    "Devanagari": [
        ("प्रिया शर्मा से बात करें।", "प्रिया शर्मा"), ("मोहन शर्मा ने भुगतान किया।", "मोहन शर्मा"),
        ("रवि कुमार को कॉल करें।", "रवि कुमार"), ("आशा राव का फोन आया।", "आशा राव"),
        ("राहुल का ऑर्डर रद्द हुआ।", "राहुल"),
    ],
    "Regional labels": [
        ("பெயர்: குமார் ராஜ்", "குமார் ராஜ்"), ("નામ: મીરા પટેલ", "મીરા પટેલ"),
        ("ಹೆಸರು: ಅನಿತಾ ರಾವ್", "ಅನಿತಾ ರಾವ್"), ("పేరు: రవి కుమార్", "రవి కుమార్"),
        ("Name: ਸਿਮਰਨ ਕੌਰ", "ਸਿਮਰਨ ਕੌਰ"), ("Name: അനു ജോസ്", "അനു ജോസ്"),
        ("নাম: অমিত দাস", "অমিত দাস"),
    ],
    "Mixed controls": [(s, None) for s in (
        "Contact Customer Support.", "Google Pay ka issue hai.", "Name: New Delhi",
        "Name: Mumbai Central", "आपका ऑर्डर रद्द हुआ।", "दिल्ली का मौसम अच्छा है।",
        "Name: Payment Successful",
    )],
    "Controls": [(s, None) for s in (
        "Acme Corp is based in New Delhi.", "Saridon", "Payment Successful", "Bank of India",
        "Order ID: 123456789012", "Google Pay is available.", "New York City", "Mumbai Central",
        "Customer Support", "The invoice is due on Friday.",
    )],
}


def main():
    for extra in ([], ["bank_account"], ["bank_account", "person_name"]):
        config = PolicyConfig(enabled=["pii"], pii_categories=[*PolicyConfig().pii_categories, *extra])
        times = []
        with GuardrailEngine(config=config) as engine:
            for _ in range(101):
                start = perf_counter()
                decision = engine.validate(CONTACT)
                times.append(1000 * (perf_counter() - start))
                if not decision.output:
                    raise RuntimeError("Check failed. Verify the optional model installation.")
        first = times.pop(0)
        print(f"PII + {extra}: first {first:.2f}, warm n=100 p50 {median(times):.2f}, "
              f"p95 {quantiles(times, n=100, method='inclusive')[94]:.2f} ms")
    for group, cases in CASES.items():
        hits = extras = expected = 0
        for text, name in cases:
            spans = {(a, b) for a, b, _ in _person_spans(text)}
            truth = {(text.index(name), text.index(name) + len(name))} if name else set()
            hits += len(spans & truth)
            extras += len(spans - truth)
            expected += len(truth)
        print(f"{group} ({len(cases)} replies): {hits} exact, {expected - hits} missed, {extras} extra")


if __name__ == "__main__":
    main()
