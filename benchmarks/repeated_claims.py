"""Measure within-request reuse on repeated synthetic claims with the local CPU models."""
from unittest.mock import patch

from agent_output_guardrails.checks import groundedness
from benchmarks.latency_bench import build_engine, run_latency_benchmark


def main():
    import json

    source = "The store closes at six every evening."
    inputs = [json.dumps(dict(user_id="demo", message=(source + " ") * n, score=1.0)) for n in (2, 8, 16)]
    engine, _, skipped = build_engine()
    with engine:
        if skipped:
            raise RuntimeError("All models are required.")
        reference = None
        for reuse in (False, True, True, False):
            dedup = groundedness._unique_inputs if reuse else lambda items: (items, None)
            with patch.object(groundedness, "_unique_inputs", dedup):
                outputs = []
                for payload in inputs:
                    d = engine.validate(payload, source=source)
                    checks = d.metadata["checks"]
                    if any(c["error"] for c in checks.values()):
                        raise RuntimeError("Checker error")
                    outputs.append((d.action, d.output, checks))
                if reference is not None and reference != outputs:
                    raise RuntimeError("Decision or score changed")
                reference = outputs
                stats = run_latency_benchmark(engine, payloads=inputs, num_requests=30, source=source)
                print("reuse", reuse, {k: round(stats[k], 2) for k in ("p50_ms", "p95_ms")}, flush=True)


if __name__ == "__main__":
    main()
