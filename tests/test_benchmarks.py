"""Tests for latency benchmarking harness."""

import pytest

from benchmarks import latency_bench
from benchmarks.latency_bench import (
    STAGES,
    BenchmarkSchema,
    build_engine,
    run_latency_benchmark,
)
from agent_output_guardrails.config import PolicyConfig
from agent_output_guardrails.engine import GuardrailEngine


def _pii_engine():
    return GuardrailEngine(schema=BenchmarkSchema, config=PolicyConfig(enabled=["pii"]))


def test_latency_benchmark_report_shape():
    """Default suite: structure only, no wall-clock assertions."""
    stats = run_latency_benchmark(_pii_engine(), num_requests=20)

    assert stats["num_requests"] == 20
    assert stats["min_ms"] <= stats["p50_ms"] <= stats["p95_ms"] <= stats["max_ms"]
    assert set(stats["stages"]) == set(STAGES)
    for stage in STAGES:
        s = stats["stages"][stage]
        assert set(s) == {"n", "p50_ms", "p95_ms"}
        assert s["n"] == 20  # every stage, including policy, is really timed
        assert 0.0 < s["p50_ms"] <= s["p95_ms"]
    assert isinstance(stats["sla_passed"], bool)


def test_build_engine_skips_unavailable_ml_stages(monkeypatch):
    monkeypatch.setattr(latency_bench, "stage_available", lambda stage: (False, "not installed"))
    engine, enabled, skipped = build_engine()

    assert enabled == ["pii"]
    assert skipped == {"toxicity": "not installed", "groundedness": "not installed"}
    assert engine.config.enabled == ["schema", "pii"]


def test_build_engine_enables_all_stages_when_available(monkeypatch):
    monkeypatch.setattr(latency_bench, "stage_available", lambda stage: (True, "ok"))
    engine, enabled, skipped = build_engine()

    assert enabled == ["pii", "toxicity", "groundedness"]
    assert skipped == {}


@pytest.mark.slow
def test_latency_benchmark_p95_under_200ms():
    stats = run_latency_benchmark(_pii_engine(), num_requests=100, p95_threshold_ms=200.0)

    assert stats["sla_passed"] is True
    assert stats["p95_ms"] < 200.0  # Must comfortably satisfy <200ms SLA


def test_cli_exits_nonzero_when_budget_missed(monkeypatch):
    monkeypatch.setattr("sys.argv", ["bench", "--core-only", "--requests", "3", "--target-p95", "0"])
    with pytest.raises(SystemExit, match="1"):
        latency_bench.main()


def test_cli_requires_models_if_requested(monkeypatch):
    monkeypatch.setattr("sys.argv", ["bench", "--require-all"])
    monkeypatch.setattr(latency_bench, "stage_available", lambda stage: (False, "missing"))
    with pytest.raises(SystemExit, match="2"):
        latency_bench.main()


def test_concurrent_latency_benchmark_records_all_requests():
    with _pii_engine() as engine:
        stats = run_latency_benchmark(engine, num_requests=15, workers=3)
        assert stats["workers"] == 3
        assert stats["requests_per_second"] > 0 and stats["first_ms"] > 0
        assert stats["stages"]["total"]["n"] == 15
        assert not stats["cache_source_embeddings"]


@pytest.mark.parametrize("args", [["--workers", "0"], ["--core-only", "--cache-source"]])
def test_invalid_benchmark_modes(monkeypatch, args):
    monkeypatch.setattr("sys.argv", ["bench", *args])
    with pytest.raises(SystemExit, match="2"):
        latency_bench.main()
