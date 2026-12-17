"""Compare serial CPU and four-caller MPS or ONNX redactions offline, without logging replies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

from agent_output_guardrails.checks.indic_ner import load_indic_detector
from agent_output_guardrails.config import PolicyConfig
from agent_output_guardrails.engine import _reason_codes
from agent_output_guardrails.onnx_cpu import create_onnx_engine
from benchmarks.india_ner import samples
from benchmarks.latency_bench import BenchmarkSchema, BENCH_SOURCE


def collect(folder, directory, device, workers, fp16=False, batch_requests=False, graph=None, threads=1):
    if graph:
        from agent_output_guardrails.checks.indic_onnx import load_onnx_names
        detector = load_onnx_names(directory, graph, threads=threads,
                                   schema=BenchmarkSchema, batch_requests=batch_requests)
    else:
        detector = load_indic_detector(directory, device=device, fp16=fp16, batch_requests=batch_requests)
    config = PolicyConfig(enabled=["schema", "pii", "toxicity", "groundedness"],
                          pii_categories=[*PolicyConfig().pii_categories, "person_name"])
    with create_onnx_engine(folder, config=config, schema=BenchmarkSchema,
                            threads=1, check_workers=4, name_detector=detector) as engine:
        def measure(text):
            spans = detector(text)
            candidate = json.dumps(dict(user_id="demo", message=text, score=1))
            result = engine.validate(candidate, source=BENCH_SOURCE)
            checks = result.metadata["checks"]
            if set(checks) != set(config.enabled) or any(c["error"] for c in checks.values()):
                raise RuntimeError("Incomplete validation")
            return spans, result.action, result.output, _reason_codes(result), checks["pii"]

        with ThreadPoolExecutor(workers) as pool:
            return list(pool.map(measure, (text for _, text, _ in samples())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("indic", type=Path)
    parser.add_argument("--batch-names", action="store_true")
    parser.add_argument("--indic-fp16", action="store_true")
    parser.add_argument("--name-graph", type=Path)
    parser.add_argument("--name-threads", type=int, default=1)
    args = parser.parse_args()
    if args.name_graph and args.indic_fp16:
        parser.error("ONNX names require FP32")
    expected = collect(args.bundle, args.indic, "cpu", 1)
    actual = collect(args.bundle, args.indic, "mps", 4, args.indic_fp16, args.batch_names,
                     args.name_graph, args.name_threads)
    changes = sum(a != b for a, b in zip(expected, actual, strict=True))
    print(f"{changes} differences across {len(expected)} replies")
    if changes:
        raise SystemExit(1)
