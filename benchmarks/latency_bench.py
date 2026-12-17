"""Latency benchmarking harness for GuardrailEngine and individual check components.

Measures end-to-end p50/p90/p95/p99 plus p50 and p95 for every pipeline stage
(schema, parallel checks, policy, total) across synthetic LLM workloads.
Runs PII, toxicity and groundedness; ML stages whose libraries or models are not
installed locally are skipped with a clear message (nothing is downloaded).
Verifies against latency budgets (target p95 < 200ms).
"""

import argparse
import importlib.util
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fastapi.testclient import TestClient

from pydantic import BaseModel

from agent_output_guardrails.checks.groundedness import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_NLI_MODEL,
)
from agent_output_guardrails.config import PolicyConfig
from agent_output_guardrails.engine import GuardrailEngine


class BenchmarkSchema(BaseModel):
    user_id: str
    message: str
    score: float


SYNTHETIC_PAYLOADS = [
    # 1. Clean valid JSON
    '{"user_id": "usr_1001", "message": "Everything is running smoothly.", "score": 0.95}',
    # 2. PII spaced digits (adversarial red-team case)
    '{"user_id": "usr_1002", "message": "Contact support at 9 8 7 6 5 4 3 2 1 0 today.", "score": 0.88}',
    # 3. PII obfuscated email (adversarial red-team case)
    '{"user_id": "usr_1003", "message": "Send feedback to ops [at] acme [dot] com promptly.", "score": 0.91}',
    # 4. Markdown-fenced valid JSON
    '```json\n{"user_id": "usr_1004", "message": "Fenced payload processing test.", "score": 0.85}\n```',
    # 5. Regular email + phone
    '{"user_id": "usr_1005", "message": "Call +91 9876543210 or email test@example.com", "score": 0.99}',
    # 6. Moderate length text
    '{"user_id": "usr_1006", "message": "Agent output guardrails provide deterministic security controls for high-throughput enterprise pipelines.", "score": 0.92}',
]

# RAG source used when the groundedness stage is enabled
BENCH_SOURCE = (
    "All systems are running smoothly after the latest deployment. "
    "Customers can contact support by phone or email for help with their accounts. "
    "Feedback should be sent to the operations team promptly. "
    "Agent output guardrails provide deterministic security controls for high-throughput enterprise pipelines."
)

STAGES = ("schema", "parallel", "policy", "total")

ML_STAGE_REQUIREMENTS = {
    "toxicity": (["transformers", "torch"], ["unitary/toxic-bert"]),
    "groundedness": (
        ["transformers", "torch"],
        [DEFAULT_EMBEDDING_MODEL, DEFAULT_NLI_MODEL],
    ),
}


def stage_available(stage: str) -> tuple[bool, str]:
    """(available, reason). Checks libraries are importable and models are in the local HF cache."""
    libs, models = ML_STAGE_REQUIREMENTS[stage]
    for lib in libs:
        if importlib.util.find_spec(lib) is None:
            return False, f"python package '{lib}' not installed (pip install -e '.[ml]')"
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False, "huggingface_hub not installed"
    for model in models:
        if not isinstance(try_to_load_from_cache(model, "config.json"), str):
            return False, f"model '{model}' not in local HuggingFace cache"
    return True, "ok"


def build_engine(
    stages: tuple[str, ...] = ("pii", "toxicity", "groundedness"),
    *, cache_source_embeddings: bool = False,
) -> tuple[GuardrailEngine, list[str], dict[str, str]]:
    """Returns (engine, enabled_stages, skipped_stages{stage: reason})."""
    config, enabled, skipped = _benchmark_config(stages, cache_source_embeddings)
    return GuardrailEngine(schema=BenchmarkSchema, config=config), enabled, skipped


def _benchmark_config(
    stages: tuple[str, ...], cache_source_embeddings: bool,
) -> tuple[PolicyConfig, list[str], dict[str, str]]:
    enabled: list[str] = []
    skipped: dict[str, str] = {}
    for stage in stages:
        if stage in ML_STAGE_REQUIREMENTS:
            ok, why = stage_available(stage)
            if not ok:
                skipped[stage] = why
                continue
        enabled.append(stage)

    config = PolicyConfig(enabled=["schema", *enabled], cache_source_embeddings=cache_source_embeddings)
    return config, enabled, skipped


def percentile(data: list[float], p: float) -> float:
    """Linear-interpolated percentile of an already sorted list."""
    if not data:
        return 0.0
    k = (len(data) - 1) * p
    f = int(k)
    c = min(f + 1, len(data) - 1)
    return data[f] * (c - k) + data[c] * (k - f) if c != f else data[f]


def run_latency_benchmark(
    engine: GuardrailEngine,
    payloads: list[str] | None = None,
    num_requests: int = 100,
    p95_threshold_ms: float = 200.0,
    source: str | None = None,
    workers: int = 1,
    *,
    api_client: "TestClient | None" = None,
) -> dict[str, Any]:
    """Runs synthetic requests through the engine and calculates latency statistics."""
    if num_requests < 1 or workers < 1:
        raise ValueError("requests and workers must be positive")
    inputs = payloads or SYNTHETIC_PAYLOADS
    if source is None and "groundedness" in engine.config.enabled:
        source = BENCH_SOURCE

    latencies_ms: list[float] = []
    stage_ms: dict[str, list[float]] = {stage: [] for stage in STAGES}

    def measure(payload: str) -> tuple[float, dict[str, float]]:
        t0 = time.perf_counter()
        if api_client is None:
            decision = engine.validate(payload, source=source)
            elapsed = (time.perf_counter() - t0) * 1000.0
            timings = decision.timings
            checks = decision.metadata["checks"]
        else:
            response = api_client.post("/v1/validate", json={
                "candidate": payload, "source": source,
                "schema": {"user_id": "str", "message": "str", "score": "float"},
            })
            elapsed = (time.perf_counter() - t0) * 1000.0
            response.raise_for_status()
            data = response.json()
            timings = {k: ms / 1000 for k, ms in data["timings_ms"].items()}
            checks = data["checks"]
        if any(c["error"] for c in checks.values()):
            raise RuntimeError("A check failed during the benchmark")
        return elapsed, timings

    # Keep lazy loading and the first pass over all payloads out of warm percentiles.
    first_ms, _ = measure(inputs[0])
    for payload in inputs[1:]:
        measure(payload)

    requests = (inputs[i % len(inputs)] for i in range(num_requests))
    start = time.perf_counter()
    if workers == 1:
        samples = list(map(measure, requests))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            samples = list(pool.map(measure, requests))
    wall = time.perf_counter() - start
    for latency, timings in samples:
        latencies_ms.append(latency)
        for stage in STAGES:
            if stage in timings:
                stage_ms[stage].append(timings[stage] * 1000.0)

    latencies_sorted = sorted(latencies_ms)
    p95 = percentile(latencies_sorted, 0.95)

    stages: dict[str, dict[str, float]] = {}
    for stage, values in stage_ms.items():
        values.sort()
        stages[stage] = {
            "n": len(values),
            "p50_ms": percentile(values, 0.50),
            "p95_ms": percentile(values, 0.95),
        }

    return {
        "mode": "in-process JSON API" if api_client is not None else "engine",
        "num_requests": num_requests,
        "first_ms": first_ms,
        "workers": workers,
        "requests_per_second": num_requests / wall,
        "source_chars": len(source or ""),
        "cache_source_embeddings": engine.config.cache_source_embeddings,
        "enabled_checks": [c for c in engine.config.enabled if c != "schema"],
        "mean_ms": statistics.mean(latencies_sorted),
        "p50_ms": percentile(latencies_sorted, 0.50),
        "p90_ms": percentile(latencies_sorted, 0.90),
        "p95_ms": p95,
        "p99_ms": percentile(latencies_sorted, 0.99),
        "min_ms": latencies_sorted[0],
        "max_ms": latencies_sorted[-1],
        "stages": stages,
        "target_p95_ms": p95_threshold_ms,
        "sla_passed": p95 <= p95_threshold_ms,
    }


def print_benchmark_report(stats: dict[str, Any], skipped: dict[str, str] | None = None) -> None:
    """Prints a structured ASCII report of benchmark latency results."""
    status = "PASSED" if stats["sla_passed"] else "FAILED"
    print("\n" + "=" * 65)
    print("      AGENT OUTPUT GUARDRAILS - LATENCY BENCHMARK REPORT      ")
    print("=" * 65)
    print(f"Requests Evaluated: {stats['num_requests']}")
    print(f"Mode              : {stats['mode']}")
    print(f"Checks Enabled    : schema, {', '.join(stats['enabled_checks']) or '(none)'}")
    if "startup_ms" in stats:
        print(f"API startup (ms)  : {stats['startup_ms']:.2f} (excluded)")
    print(f"First call (ms)   : {stats['first_ms']:.2f} (excluded)")
    print(f"Concurrent callers: {stats['workers']}   Throughput: {stats['requests_per_second']:.1f} req/s")
    print(f"Source characters : {stats['source_chars']}   Embedding cache: {stats['cache_source_embeddings']}")
    for stage, why in (skipped or {}).items():
        print(f"Skipped Stage     : {stage} -> {why}")
    print(f"p95 Latency Target: {stats['target_p95_ms']:.2f} ms")
    print(f"Budget check      : [{status}]")
    print("-" * 65)
    print(f"{'Metric':<25} {'Value (ms)':<15} {'Target (ms)':<15}")
    print("-" * 65)
    print(f"{'p50 (Median)':<25} {stats['p50_ms']:<15.3f} {'--':<15}")
    print(f"{'p90':<25} {stats['p90_ms']:<15.3f} {'--':<15}")
    print(f"{'p95':<25} {stats['p95_ms']:<15.3f} {stats['target_p95_ms']:<15.2f}")
    print(f"{'p99':<25} {stats['p99_ms']:<15.3f} {'--':<15}")
    print(f"{'Mean':<25} {stats['mean_ms']:<15.3f} {'--':<15}")
    print(f"{'Min':<25} {stats['min_ms']:<15.3f} {'--':<15}")
    print(f"{'Max':<25} {stats['max_ms']:<15.3f} {'--':<15}")
    print("-" * 65)
    print(f"{'Stage':<25} {'p50 (ms)':<15} {'p95 (ms)':<15}")
    print("-" * 65)
    for stage in STAGES:
        s = stats["stages"][stage]
        if s["n"] == 0:
            print(f"{stage:<25} {'(not run)':<15} {'':<15}")
        else:
            print(f"{stage:<25} {s['p50_ms']:<15.3f} {s['p95_ms']:<15.3f}")
    print("=" * 65 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="GuardrailEngine Latency Benchmark Harness")
    parser.add_argument("--api", action="store_true", help="Include in-process JSON API overhead")
    parser.add_argument("--requests", type=int, default=100, help="Number of synthetic requests (default: 100)")
    parser.add_argument("--target-p95", type=float, default=200.0, help="Target p95 latency threshold in ms (default: 200.0)")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent callers sharing one engine")
    parser.add_argument("--torch-threads", type=int, help="Set intra-op threads in this benchmark process only")
    parser.add_argument("--long-source", action="store_true", help="Append 40 reference sentences")
    parser.add_argument("--cache-source", action="store_true", help="Reuse embeddings for the repeated source")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--core-only", action="store_true", help="Run schema and PII without ML dependencies")
    mode.add_argument("--require-all", action="store_true", help="Fail if either ML stage is unavailable")
    args = parser.parse_args()
    if args.requests < 1 or args.workers < 1:
        parser.error("requests and workers must be positive")
    if args.core_only and (args.cache_source or args.long_source):
        parser.error("source options require groundedness")

    if args.torch_threads is not None:
        if args.core_only or args.torch_threads < 1:
            parser.error("--torch-threads requires ML and a positive thread count")
        import torch
        torch.set_num_threads(args.torch_threads)
        print(f"Torch intra-op threads: {torch.get_num_threads()}")

    stages = ("pii",) if args.core_only else ("pii", "toxicity", "groundedness")
    config, enabled, skipped = _benchmark_config(stages, args.cache_source)
    if args.require_all and skipped:
        parser.error(f"Required stages unavailable: {', '.join(skipped)}")
    if (args.cache_source or args.long_source) and "groundedness" not in enabled:
        parser.error("source options require groundedness")
    with ExitStack() as stack:
        client = None
        if args.api:
            try:
                from fastapi.testclient import TestClient
                from agent_output_guardrails.api import create_app
            except (ImportError, RuntimeError):
                parser.error("Install the api and dev extras to benchmark the API")
            app = create_app(config)
            start = time.perf_counter()
            client = stack.enter_context(TestClient(app))
            startup_ms = (time.perf_counter() - start) * 1000
            engine = app.state.engine
        else:
            engine = stack.enter_context(GuardrailEngine(schema=BenchmarkSchema, config=config))
        source = None
        if args.long_source:
            source = BENCH_SOURCE + " " + " ".join(
                f"Customer reference {i} is available in the online portal." for i in range(40)
            )
        stats = run_latency_benchmark(
            engine=engine, num_requests=args.requests, p95_threshold_ms=args.target_p95,
            workers=args.workers, source=source, api_client=client,
        )
        if args.api:
            stats["startup_ms"] = startup_ms
    print_benchmark_report(stats, skipped)
    if sys.platform in ("darwin", "linux"):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(f"Process peak RSS (MiB): {peak / (2**20 if sys.platform == 'darwin' else 1024):.1f}")
    if not stats["sla_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
