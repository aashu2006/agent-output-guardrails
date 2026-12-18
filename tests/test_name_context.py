from types import SimpleNamespace

import pytest

from agent_output_guardrails.checks import name_context, pii


def test_phrase_shape_alone_is_not_a_person():
    calls = []

    def model(text):
        calls.append(text)
        return SimpleNamespace(ents=[])

    assert not name_context.person_offsets("Example Person ka refund pending hai.", model)
    assert "My name is Example Person." in calls
    assert not name_context.person_offsets("Contact Amit.", model)
    assert "Dr. Amit replied to the email." in calls


def test_no_transliteration_without_optional_package(monkeypatch):
    monkeypatch.setattr(name_context, "TRANSLITERATION_AVAILABLE", False)
    assert not list(name_context.contextual_people("नाम: प्रिया शर्मा", pytest.fail, set()))


@pytest.mark.slow
@pytest.mark.parametrize("text,name", [
    ("Please contact amit patel.", "amit patel"),
    ("Ravi Kumar ka refund pending hai.", "Ravi Kumar"),
    ("Mohan Sharma ne payment ki.", "Mohan Sharma"),
    ("प्रिया शर्मा से बात करें।", "प्रिया शर्मा"),
    ("मोहन शर्मा ने भुगतान किया।", "मोहन शर्मा"),
    ("रवि कुमार को कॉल करें।", "रवि कुमार"),
    ("பெயர்: குமார் ராஜ்", "குமார் ராஜ்"),
    ("નામ: મીરા પટેલ", "મીરા પટેલ"),
    ("ಹೆಸರು: ಅನಿತಾ ರಾವ್", "ಅನಿತಾ ರಾವ್"),
    ("పేరు: రవి కుమార్", "రవి కుమార్"),
    ("Name: ਸਿਮਰਨ ਕੌਰ", "ਸਿਮਰਨ ਕੌਰ"),
    ("Name: അനു ജോസ്", "അനു ജോസ്"),
])
def test_real_model_preserves_original_offsets(text, name):
    pytest.importorskip("en_core_web_sm")
    if not name.isascii():
        pytest.importorskip("anyascii")
    result = pii.PIIScanner(["person_name"]).check(text)
    assert result.transformed_output == text.replace(name, "[PERSON_NAME]")
    assert result.metadata == {"found": {"person_name": 1}}


@pytest.mark.slow
def test_no_people_in_support_phrases():
    pytest.importorskip("en_core_web_sm")
    scanner = pii.PIIScanner(["person_name"])
    for text in ("Contact Customer Support.", "Google Pay ka issue hai.", "Name: New Delhi",
                 "दिल्ली का मौसम अच्छा है।", "आपका ऑर्डर रद्द हुआ।"):
        result = scanner.check(text)
        assert result.passed and result.transformed_output is None


@pytest.mark.slow
def test_contact_label_and_second_context():
    pytest.importorskip("en_core_web_sm")
    scanner = pii.PIIScanner(["person_name", "email"])
    for text, expected in [
        ("Call Vikram today.", "Call [PERSON_NAME] today."),
        ("Talk to Anjali Nair about the invoice.", "Talk to [PERSON_NAME] about the invoice."),
        ("Email sales@example.org today.", "Email [REDACTED_EMAIL] today."),
        ("Arun Das se pooch lo.", "[PERSON_NAME] se pooch lo."),
    ]:
        assert scanner.check(text).transformed_output == expected
    for text in ("Name: System", "Name: Unavailable", "नाम: सेवा केंद्र", "Contact dispatch."):
        assert scanner.check(text).passed


@pytest.mark.slow
def test_contextual_names_and_support_controls():
    pytest.importorskip("en_core_web_sm")
    scanner = pii.PIIScanner(["person_name"])
    for template, name in [
        ("I spoke with {} this morning.", "Manish Bhat"),
        ("{} ko call karo.", "Arjun"),
        ("{} ka bill aaya.", "Amit Mishra"),
        ("Name: {}", "Harish Krishnan"),
        ("{} sent the parcel.", "Irfan"),
        ("Reach {} by phone.", "Parth"),
        ("{} se baat hui.", "Isha"),
    ]:
        assert scanner.check(template.format(name)).transformed_output == template.format("[PERSON_NAME]")
    for text in ("Name: Kolkata", "नाम: ग्राहक सेवा", "Payment kal hua.", "Please call soon."):
        result = scanner.check(text)
        assert result.passed and result.transformed_output is None


@pytest.mark.slow
def test_indian_contact_cues_and_unrelated_labels():
    pytest.importorskip("en_core_web_sm")
    scanner = pii.PIIScanner(["person_name"])
    for template, name in [
        ("{} ko call karo.", "Amit"), ("This is {}.", "Tarun"),
        ("I spoke with {} today.", "Vishal Kulkarni"),
        ("{} ka order hai.", "Varun Malhotra"), ("Name: {}", "Pranav"),
    ]:
        assert scanner.check(template.format(name)).transformed_output == template.format("[PERSON_NAME]")
    for text in ("Contact Marketing.", "Name: Jaipur", "Name: Chennai", "Payment ho gaya."):
        assert scanner.check(text).passed


def test_unseen_names_are_separate_from_hints():
    from benchmarks.name_generalization import GROUPS

    for items in GROUPS.values():
        for _, name in items:
            assert name.split()[0].casefold() not in name_context._GIVEN_NAMES


def test_payment_requires_person_evidence():
    def no_names(text):
        return SimpleNamespace(ents=[])

    assert not name_context.person_offsets("Example Person paid $12.", no_names)

    def company(text):
        if text.startswith("Example Person"):
            return SimpleNamespace(ents=[SimpleNamespace(
                label_="ORG", text="Example Person", start_char=0, end_char=14,
            )])
        pytest.fail("An organization should not be reclassified by the payment pass")

    assert not name_context.person_offsets("Example Person paid $12.", company)


@pytest.mark.slow
def test_payment_name_and_merchant_boundaries():
    pytest.importorskip("en_core_web_sm")
    scanner = pii.PIIScanner(["person_name"])
    for ending in ("", "."):
        result = scanner.check("Akshat Patil paid $20 to Subway" + ending)
        assert result.transformed_output == "[PERSON_NAME] paid $20 to Subway" + ending
    for business in ("Google Pay", "Air India", "Indian Railways", "Kotak Bank"):
        result = scanner.check(f"{business} paid $20 to Subway")
        assert result.passed and result.transformed_output is None


def test_payment_model_error_blocks_instead_of_returning_original(monkeypatch):
    from agent_output_guardrails import GuardrailEngine, PolicyConfig

    def broken_model(text):
        if text.startswith("My colleague"):
            raise RuntimeError("unavailable")
        return SimpleNamespace(ents=[])

    monkeypatch.setattr(pii, "_person_spans", lambda text: name_context.person_offsets(text, broken_model))
    with GuardrailEngine(config=PolicyConfig(enabled=["pii"], pii_categories=["person_name"])) as engine:
        result = engine.validate("Example Person paid $12.")
        assert result.action.value == "block" and result.output is None
        assert result.metadata["checks"]["pii"]["error"]
