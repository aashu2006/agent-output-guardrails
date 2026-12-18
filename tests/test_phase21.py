import pytest

from agent_output_guardrails.checks.indic_ner import IndicDetector, load_indic_detector
from agent_output_guardrails.checks.indic_onnx import _static_fields, load_onnx_names
from agent_output_guardrails.checks.organization_context import filter_organizations
from benchmarks import entity_cases, india_cases
from benchmarks.latency_bench import BenchmarkSchema


def test_independent_entity_sets():
    seen = set()
    for size, cases in [(240, india_cases.challenge), (560, entity_cases.challenge), (140, entity_cases.holdout),
                        (240, entity_cases.support), (120, entity_cases.payment_holdout)]:
        rows = list(cases())
        assert len(rows) == size
        for _, marked in rows:
            assert marked.count("[") == marked.count("]") <= 1
            text = marked.replace("[", "").replace("]", "")
            assert text not in seen
            seen.add(text)


@pytest.mark.parametrize("line,word", [
    ("Company name: Orbit", "Orbit"),
    ("Please contact Orbit Logistics for a quote.", "Orbit"),
    ("Employer: Orbit Bank", "Orbit Bank"),
    ("Nova Pvt Ltd signed.", "Nova"),
    ("Orbit Electronics Pvt. Ltd submitted a quote.", "Orbit Electronics"),
    ("The company is Orbit Finance.", "Orbit"),
    ("Payment processor: Orbit Capital", "Orbit"),
    ("Legal entity: Orbit Technologies", "Orbit"),
])
def test_business_context_filters_only_supported_predictions(line, word):
    start = line.index(word)
    assert not filter_organizations(line, [(start, start + len(word))])


@pytest.mark.parametrize("line", [
    "We use Aman for payroll.", "Payment processor contact: Aman",
    "Aman joined Nova Electronics Pvt Ltd.", "Aman from Nova Finance Ltd called.",
    "Please contact Aman.", "Aman works at Star Motors.", "Company contact: Aman",
    "Company name: Aman Verma", "Aman from Orbit Bank called.", "Employer: Aman handles our account.",
])
def test_retains_people_and_ambiguous_contacts(line):
    start = line.index("Aman")
    span = [(start, start + 4)]
    assert filter_organizations(line, span) == span


def test_partial_overlap_and_mixed_spans():
    line = "Ask Aman from Nova Bank."
    assert filter_organizations(line, [(4, 8), (14, 18)]) == [(4, 8)]
    assert filter_organizations(line, [(4, 18)]) == [(4, 18)]


def test_precomputed_labels_still_redact_and_never_cache_inputs():
    calls = []

    def predict(texts):
        calls.extend(texts)
        return [[(0, len(t))] for t in texts]

    run = _static_fields(IndicDetector(predict), BenchmarkSchema)
    assert calls == list(BenchmarkSchema.model_fields)
    for _ in range(2):
        assert run(["message", "demo", "other"]) == [[(0, 7)], [(0, 4)], [(0, 5)]]
    assert calls[-4:] == ["demo", "other"] * 2


def test_invalid_settings_rejected_before_loading(tmp_path):
    with pytest.raises(ValueError):
        load_onnx_names(tmp_path, tmp_path, threads=True)
    with pytest.raises(ValueError):
        load_indic_detector(tmp_path, organization_context="false")
    with pytest.raises(ValueError):
        load_indic_detector(tmp_path, batch_requests=True)


@pytest.mark.parametrize("batched", [False, True])
def test_cpu_organization_context_is_opt_in(monkeypatch, tmp_path, batched):
    from agent_output_guardrails.checks import indic_onnx

    def predict(texts):
        return [[(0, 5)] for _ in texts]

    monkeypatch.setattr(indic_onnx, "_load", lambda *args: IndicDetector(predict))
    assert load_onnx_names(tmp_path, tmp_path)("Orbit Motors Ltd") == [(0, 5)]
    detect = load_onnx_names(tmp_path, tmp_path, batch_requests=batched, organization_context=True)
    lookup = detect.for_fields(["Orbit Motors Ltd", "Rohan called."])
    assert lookup("Orbit Motors Ltd") == []
    assert lookup("Rohan called.") == [(0, 5)]
    with pytest.raises(ValueError):
        load_onnx_names(tmp_path, tmp_path, organization_context="false")
