"""Groundedness eval harness: dataset shape and metric maths (fast, fake models)."""
from collections import Counter

import pytest

from benchmarks.groundedness_eval import evaluate, load_items, source_size
from agent_output_guardrails.checks.groundedness import GroundednessChecker


def test_dataset_is_30_balanced_items():
    items = load_items()
    assert len(items) == 30
    assert Counter(i["type"] for i in items) == {"supported": 10, "contradicted": 10, "unsupported": 10}
    assert len({i["id"] for i in items}) == 30
    for i in items:
        assert i["label"] == ("grounded" if i["type"] == "supported" else "ungrounded")
        assert i["source"].strip() and i["answer"].strip()
    tricks = Counter(i.get("trick") for i in items if i["type"] == "contradicted")
    assert set(tricks) == {"number", "negation", "name"}


def test_source_sizes_are_mixed():
    sizes = Counter(source_size(i["source"]) for i in load_items())
    assert sizes == {"short": 15, "paragraph": 15}


def test_metrics_with_fake_checker():
    # fake NLI: entail only when the answer appears word for word in the source
    checker = GroundednessChecker(
        embedder=lambda claims, chunks: [[0.9] * len(chunks) for _ in claims],
        nli_classifier=lambda pairs: [0.95 if h.rstrip(".") in p else 0.05 for p, h in pairs],
    )
    items = [
        {"id": 1, "source": "The sky is blue today.", "answer": "The sky is blue today.",
         "label": "grounded", "type": "supported"},
        {"id": 2, "source": "The sky is blue today.", "answer": "The sky is green today.",
         "label": "ungrounded", "type": "contradicted"},
        {"id": 3, "source": "The sky is blue today.", "answer": "Clear blue sky seen today.",
         "label": "grounded", "type": "supported"},   # paraphrase -> false positive
        {"id": 4, "source": "The sky is blue today.", "answer": "Birds are flying south now.",
         "label": "ungrounded", "type": "unsupported"},
    ]
    o = evaluate(checker, items)["overall"]
    assert (o["tp"], o["fp"], o["fn"], o["tn"]) == (2, 1, 0, 1)
    assert o["accuracy"] == pytest.approx(0.75)
    assert o["precision"] == pytest.approx(2 / 3)
    assert o["recall"] == pytest.approx(1.0)


def test_check_error_counts_as_caught():
    checker = GroundednessChecker(embedder=lambda c, k: 1 / 0, nli_classifier=lambda p: [])
    items = [{"id": 1, "source": "A long enough source text.", "answer": "A long enough answer here.",
              "label": "ungrounded", "type": "unsupported"}]
    report = evaluate(checker, items)
    assert report["errors"] == 1
    assert report["overall"]["tp"] == 1


def test_heldout_set_is_15_balanced_items():
    from benchmarks.groundedness_eval import DATA_PATH
    items = load_items(DATA_PATH.with_name("groundedness_heldout.json"))
    assert len(items) == 15
    assert Counter(i["type"] for i in items) == {"supported": 5, "contradicted": 5, "unsupported": 5}
    assert Counter(source_size(i["source"]) for i in items)["paragraph"] >= 5
    tuning_sources = {i["source"] for i in load_items()}
    assert not tuning_sources & {i["source"] for i in items}   # different topics, no overlap


def test_support_splits_are_disjoint_and_balanced():
    from benchmarks.groundedness_eval import DATA_PATH
    original = load_items() + load_items(DATA_PATH.with_name("groundedness_heldout.json"))
    sources = {item["source"] for item in original}
    for split, size in [("eval", 108), ("heldout", 54)]:
        items = load_items(DATA_PATH.with_name(f"support_{split}.json"))
        assert len(items) == len({i["id"] for i in items}) == size
        assert len({(i["source"], i["answer"]) for i in items}) == size
        assert Counter(i["domain"] for i in items) == {
            domain: size // 3 for domain in ("support", "commerce", "docs")
        }
        for item in items:
            assert item["label"] == ("grounded" if item["type"] == "supported" else "ungrounded")
        current = {i["source"] for i in items}
        assert len(current) == size // 3 and not current & sources
        for src in current:
            assert {i["type"] for i in items if i["source"] == src} == {
                "supported", "contradicted", "unsupported"
            }
        sources.update(current)


def test_all_keeps_reports_separate_and_flags_checker_errors(monkeypatch, capsys):
    from benchmarks import groundedness_eval as bench
    checker = GroundednessChecker(embedder=lambda *args: 1 / 0, nli_classifier=lambda pairs: [])
    monkeypatch.setattr(bench, "GroundednessChecker", lambda: checker)
    monkeypatch.setattr("sys.argv", ["groundedness_eval", "--all"])
    with pytest.raises(SystemExit, match="checker errors"):
        bench.main()
    out = capsys.readouterr().out
    for path in bench.SPLITS:
        assert path.name in out
    assert out.count("confusion matrix") == 4
    assert "false blocks=" in out
