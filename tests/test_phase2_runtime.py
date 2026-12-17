from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest

from agent_output_guardrails.checks.groundedness import GroundednessChecker
from agent_output_guardrails.checks.toxicity import ToxicityScanner
from agent_output_guardrails.checks._model_loading import MODEL_LOAD_LOCK
from agent_output_guardrails.config import PolicyConfig
from agent_output_guardrails.engine import GuardrailEngine
from agent_output_guardrails.onnx_cpu import LABELS, MODELS, _StrictToxicity, create_onnx_engine
from benchmarks.india_ner import samples, evaluate
from benchmarks.onnx_load import Coalesce


def test_frozen_challenge_counts_partial_masks(monkeypatch):
    rows = list(samples())
    assert len({text for _, text, _ in rows}) == len(rows) == 240
    assert sum(len(expected) for _, _, expected in rows) == 160
    monkeypatch.setattr("benchmarks.india_ner.samples", lambda: [("name", "A B", {(0, 3)})])
    assert evaluate(lambda _: [(0, 1)])["total"] == {"fp": 1, "fn": 1}


def test_lazy_loaders_share_lock_but_warm_checks_bypass_it(monkeypatch):
    ground, tox = GroundednessChecker(), ToxicityScanner()
    barrier = Barrier(2)

    def initialize(obj, attribute):
        assert MODEL_LOAD_LOCK.locked()
        value = object()
        setattr(obj, attribute, value)
        return value

    monkeypatch.setattr(ground, "_load_embedder", lambda: initialize(ground, "_embedder"))
    monkeypatch.setattr(tox, "_load_classifier", lambda: initialize(tox, "_classifier"))

    def run(get):
        barrier.wait(timeout=5)
        return get()

    with ThreadPoolExecutor(2) as workers:
        loaded = list(workers.map(run, [ground._get_embedder, tox._get_classifier]))
    assert loaded == [ground._get_embedder(), tox._get_classifier()]


def test_onnx_bundle_rejects_invalid_settings_and_wrong_labels(tmp_path):
    import json

    with pytest.raises(ValueError, match="caching"):
        create_onnx_engine(tmp_path, config=PolicyConfig(cache_source_embeddings=True))
    (tmp_path / "manifest.json").write_text(json.dumps({"models": MODELS, "labels": {**LABELS, "nli": []}}))
    with pytest.raises(ValueError, match="label"):
        create_onnx_engine(tmp_path, config=PolicyConfig())


def test_offset_encoding_errors_block_instead_of_falling_back():
    def broken(*args, **kwargs):
        raise ValueError("private input")

    scanner = _StrictToxicity(classifier=SimpleNamespace(tokenizer=broken))
    with GuardrailEngine(config=PolicyConfig(enabled=["toxicity"]), toxicity_scanner=scanner) as engine:
        d = engine.validate("private input")
    assert d.action.value == "block" and d.output is None
    assert d.metadata["checks"]["toxicity"]["error"]
    assert "private input" not in str(d)


def test_batch_splits_by_request_and_fails_closed(monkeypatch):
    from threading import Event

    waiting = Event()
    release = Event()

    def pause(_):
        waiting.set()
        assert release.wait(5)

    monkeypatch.setattr("benchmarks.onnx_load.sleep", pause)

    class Scores:
        tokenizer = None

        def __call__(self, rows):
            return [0.1, 0.2, 0.9][:len(rows)]

    batch = Coalesce(Scores())
    class SignalList(list):
        def append(self, item):
            super().append(item)
            if len(self) == 2:
                release.set()

    batch.pending = SignalList()
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(batch, ["a", "b"])
        assert waiting.wait(5)
        second = pool.submit(batch, ["c"])
        assert first.result() == [0.1, 0.2]
        assert second.result() == [0.9]
    with pytest.raises(ValueError, match="Incomplete"):
        batch(["a", "b", "c", "d"])


def test_indic_spans_preserve_unicode_offsets_and_trim_spaces():
    from agent_output_guardrails.checks.indic_ner import _spans

    text = "नाम: रीमा राय।"
    start, end = text.index(" "), text.index("।")
    tags = ["O", "B-PERSON", "I-PERSON", "O"]
    offsets = [(0, start), (start, start + 5), (start + 5, end), (end, end + 1)]
    assert list(_spans(text, offsets, tags)) == [(start + 1, end)]
    with pytest.raises(ValueError):
        list(_spans(text, offsets, tags[:-1]))


def test_injected_names_work_in_text_and_nested_json():
    import json
    from agent_output_guardrails.checks.pii import PIIScanner

    def detect(text):
        return [(0, 4)] if text.startswith("Demo") else []

    scanner = PIIScanner(["email", "person_name"], name_detector=detect)
    assert scanner.check("De\u200bmo here").transformed_output == "[PERSON_NAME] here"
    payload = {"contact": ["Demo", "x@example.org"], "Demo key": "ok"}
    result = scanner.check(json.dumps(payload), {"parsed": payload})
    assert json.loads(result.transformed_output) == {
        "contact": ["[PERSON_NAME]", "[REDACTED_EMAIL]"], "[PERSON_NAME] key": "ok",
    }
    assert result.metadata == {"found": {"person_name": 2, "email": 1}}
    with pytest.raises(ValueError):
        PIIScanner(["phone"], name_detector=detect)


@pytest.mark.parametrize("bad", [None, [(-1, 4)], [(3, 3)], [(0, 8)], [(1, 3), (2, 4)], [(False, 4)]])
def test_invalid_person_offsets_block_without_disclosing_input(bad):
    config = PolicyConfig(enabled=["pii"], pii_categories=["person_name"])
    with GuardrailEngine(config=config, name_detector=lambda _: bad) as engine:
        d = engine.validate("private")
    assert d.action.value == "block" and d.output is None
    assert d.metadata["checks"]["pii"]["error"]
    assert "private" not in str(d)


def test_nonfinite_onnx_output_is_rejected():
    np = pytest.importorskip("numpy")
    from agent_output_guardrails.onnx_cpu import _Session

    session = object.__new__(_Session)
    session.key = "nli"
    session.inputs = {"input_ids"}
    session.encoder = SimpleNamespace(encode_batch=lambda _: [SimpleNamespace(ids=[1])])
    session.session = SimpleNamespace(run=lambda *_: [np.array([[0., np.nan, 0.]])])
    with pytest.raises(ValueError, match="Unexpected ONNX"):
        session([("source", "candidate")])


@pytest.mark.parametrize("workers", [True, -1, 0, 1.5])
def test_engine_rejects_invalid_worker_counts(workers):
    with pytest.raises(ValueError, match="check_workers"):
        GuardrailEngine(check_workers=workers)


def test_checker_error_blocks_under_four_concurrent_callers():
    config = PolicyConfig(enabled=["toxicity"])
    barrier = Barrier(4)

    def classify(texts):
        barrier.wait(timeout=5)
        if texts == ["broken"]:
            raise RuntimeError("private")
        return [0.1] * len(texts)

    with GuardrailEngine(config=config, check_workers=4, toxicity_scanner=ToxicityScanner(classifier=classify)) as engine:
        with ThreadPoolExecutor(4) as callers:
            decisions = list(callers.map(engine.validate, ["first", "broken", "third", "fourth"]))
    assert [d.action.value for d in decisions] == ["allow", "block", "allow", "allow"]
    assert decisions[1].output is None and "private" not in str(decisions[1])


def test_overlapping_subwords_merge_without_joining_separate_people():
    from agent_output_guardrails.checks.indic_ner import _spans

    assert _spans(" रीमा अर्जुन", [(0, 2), (1, 3), (3, 5), (5, 12)],
                  ["B-PERSON", "B-PERSON", "I-PERSON", "B-PERSON"]) == [(1, 5), (6, 12)]


def test_indic_batches_normalized_fields_per_request_and_rejects_short_batches():
    import json
    from agent_output_guardrails.checks.indic_ner import IndicDetector
    from agent_output_guardrails.checks.pii import PIIScanner

    batches = []

    def predict(texts):
        batches.append(texts)
        return [[(0, 4)] if text == "Demo" else [] for text in texts]

    payload = {"Demo": ["De\u200bmo", "Demo", " ", *map(str, range(8))]}
    scanner = PIIScanner(["person_name"], name_detector=IndicDetector(predict))
    for _ in range(2):
        result = scanner.check(json.dumps(payload), {"parsed": payload})
        assert result.metadata["found"]["person_name"] == 3
    assert [len(batch) for batch in batches] == [8, 1, 8, 1]
    broken = PIIScanner(["person_name"], name_detector=IndicDetector(lambda _: []))
    assert broken.check(json.dumps(payload), {"parsed": payload}).error


def test_indic_device_must_be_supported_and_available(tmp_path, monkeypatch):
    import sys
    from agent_output_guardrails.checks.indic_ner import load_indic_detector

    with pytest.raises(ValueError, match="cpu or mps"):
        load_indic_detector(tmp_path, device="unknown")

    with pytest.raises(ValueError, match="fp16"):
        load_indic_detector(tmp_path, fp16=True)
    with pytest.raises(ValueError, match="fp16"):
        load_indic_detector(tmp_path, device="mps", fp16="false")

    mps = SimpleNamespace(is_available=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(backends=SimpleNamespace(mps=mps)))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        XLMRobertaTokenizerFast=None, XLMRobertaForTokenClassification=None,
    ))
    with pytest.raises(RuntimeError, match="MPS is unavailable"):
        load_indic_detector(tmp_path, device="mps")


def test_indic_gpu_failure_blocks_and_releases_gate(tmp_path, monkeypatch):
    import sys
    from agent_output_guardrails.checks.indic_ner import load_indic_detector

    devices = []

    class Inputs(dict):
        def to(self, device):
            devices.append(device)
            return self

    class Model:
        config = SimpleNamespace(id2label={0: "B-PERSON", 1: "I-PERSON"})

        def eval(self):
            return self

        def to(self, device):
            devices.append(device)
            return self

        def __call__(self):
            raise RuntimeError("private")

    def tokenize(*args, **kwargs):
        return Inputs(offset_mapping=SimpleNamespace(tolist=lambda: [[[0, 1]]]))

    model = SimpleNamespace(from_pretrained=lambda *a, **kw: (Model(), {"missing_keys": [], "mismatched_keys": []}))
    tokenizer = SimpleNamespace(from_pretrained=lambda *a, **kw: tokenize)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        XLMRobertaTokenizerFast=tokenizer, XLMRobertaForTokenClassification=model,
    ))
    mps = SimpleNamespace(is_available=lambda: True)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        backends=SimpleNamespace(mps=mps), inference_mode=lambda: lambda f: f,
    ))
    detector = load_indic_detector(tmp_path, device="mps")
    config = PolicyConfig(enabled=["pii"], pii_categories=["person_name"])
    with GuardrailEngine(config=config, name_detector=detector) as engine:
        for _ in range(2):
            decision = engine.validate("private")
            assert decision.action.value == "block" and decision.output is None
            assert decision.metadata["checks"]["pii"]["error"]
            assert "private" not in str(decision)
    assert devices == ["mps"] * 3


@pytest.mark.parametrize("broken", [False, True])
def test_name_batch_keeps_callers_separate_and_rejects_incomplete_results(broken):
    from threading import Lock
    from agent_output_guardrails.checks.indic_ner import _ShortBatch

    batches = []
    ready = Barrier(4)
    lock = Lock()

    class Device:
        def __enter__(self):
            ready.wait(timeout=5)
            lock.acquire()

        def __exit__(self, *args):
            lock.release()

    def predict(texts):
        batches.append(len(texts))
        return [] if broken else [[(0, len(text))] for text in texts]

    detector = _ShortBatch(predict)
    detector._device = Device()
    requests = [["A"], ["BB", "CCC"], ["DDDD"], ["EEEEE", "FFFFFF"]]
    with ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(detector, fields) for fields in requests]
        for fields, future in zip(requests, futures):
            if broken:
                with pytest.raises(RuntimeError, match="Name batch failed"):
                    future.result(timeout=10)
            else:
                assert future.result(timeout=10) == [[(0, len(text))] for text in fields]
    assert batches == [6]
    assert not detector._pending
