from types import SimpleNamespace

import pytest

from agent_output_guardrails.checks import name_context, pii


def test_phrase_shape_alone_is_not_a_person():
    calls = []

    def model(text):
        calls.append(text)
        return SimpleNamespace(ents=[])

    assert not name_context.person_offsets("Example Person ka refund pending hai.", model)
    assert calls == ["Example Person ka refund pending hai.", "My name is Example Person."]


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
