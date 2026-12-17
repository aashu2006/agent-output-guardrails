"""Local FP32 traffic test and scheduling experiments. No network or raw decision logs."""
import argparse
from concurrent.futures import Future
from contextlib import ExitStack
import json
from pathlib import Path
from threading import Lock
from time import perf_counter, sleep

from agent_output_guardrails.config import PolicyConfig
from agent_output_guardrails.onnx_cpu import create_onnx_engine
from benchmarks.latency_bench import BenchmarkSchema, build_engine, run_latency_benchmark
from benchmarks.onnx_pipeline import decisions, verify


class Coalesce:
    """Benchmark-only experiment grouping simultaneous toxicity windows."""
    def __init__(self, classifier):
        self.classifier = classifier
        self.tokenizer = classifier.tokenizer
        self.lock = Lock()
        self.pending = []

    def __call__(self, chunks):
        result = Future()
        with self.lock:
            leader = not self.pending
            self.pending.append((chunks, result))
        if leader:
            sleep(.001)
            with self.lock:
                group, self.pending = self.pending, []
            try:
                combined = [text for rows, _ in group for text in rows]
                scores = self.classifier(combined)
                if len(scores) != len(combined):
                    raise ValueError("Incomplete model output")
            except Exception as exc:
                for _, future in group:
                    future.set_exception(exc)
            else:
                start = 0
                for rows, future in group:
                    future.set_result(scores[start:start + len(rows)])
                    start += len(rows)
        return result.result()


def run(args):
    config = PolicyConfig(enabled=["schema", "pii", "toxicity", "groundedness"])
    detector = None
    if args.indic:
        if args.name_graph:
            from agent_output_guardrails.checks.indic_onnx import load_onnx_names
            detector = load_onnx_names(args.indic, args.name_graph, threads=args.name_threads,
                                       schema=BenchmarkSchema, batch_requests=args.batch_names)
        else:
            from agent_output_guardrails.checks.indic_ner import load_indic_detector
            detector = load_indic_detector(
                args.indic, device=args.indic_device, fp16=args.indic_fp16, batch_requests=args.batch_names,
            )
        config = PolicyConfig(enabled=config.enabled, pii_categories=[*config.pii_categories, "person_name"])
    reference = None
    if args.verify:
        base, _, skipped = build_engine()
        with base:
            if skipped:
                raise RuntimeError("Missing reference model")
            reference = list(decisions(base))
    for schedule in args.schedules:
        def factory(config, schema=None):
            engine = create_onnx_engine(
                args.folder, config=config, schema=schema, threads=args.threads,
                name_detector=detector,
                check_workers=2 if schedule == "default" else 4,
            )
            if schedule == "batch":
                scanner = engine.toxicity_check
                scanner._classifier = Coalesce(scanner._get_classifier())
            return engine

        with ExitStack() as stack:
            start = perf_counter()
            client = None
            if args.api:
                from fastapi.testclient import TestClient
                from agent_output_guardrails.api import create_app

                client = stack.enter_context(TestClient(create_app(config, engine_factory=factory)))
                engine = client.app.state.engine
            else:
                engine = stack.enter_context(factory(config, BenchmarkSchema))
            startup = perf_counter() - start
            if reference is not None:
                verify(engine, reference, args.workers)
            stats = run_latency_benchmark(engine, num_requests=args.requests, workers=args.workers,
                                          p95_threshold_ms=150, api_client=client)
            metrics = {k: round(stats[k], 3) for k in ("p50_ms", "p95_ms", "p99_ms", "requests_per_second")}
            metrics.update(schedule=schedule, callers=args.workers, requests=args.requests,
                           api=args.api, startup_s=round(startup, 3))
            if args.indic:
                metrics.update(batch_names=args.batch_names, indic_fp16=args.indic_fp16, indic_device=args.indic_device)
            print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--schedules", nargs="+", choices=["default", "pool", "batch"], default=["default"])
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--requests", type=int, default=384)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--indic", type=Path, help="Include a local Chitragupta model")
    parser.add_argument("--name-graph", type=Path)
    parser.add_argument("--name-threads", type=int, default=1)
    parser.add_argument("--indic-device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--batch-names", action="store_true")
    parser.add_argument("--indic-fp16", action="store_true")
    parser.add_argument("--api", action="store_true")
    args = parser.parse_args()
    if args.name_graph and (not args.indic or args.indic_device != "cpu"):
        parser.error("--name-graph requires --indic and CPU")
    if (args.indic_fp16 or (args.batch_names and not args.name_graph)) and args.indic_device != "mps":
        parser.error("Name batching and FP16 require --indic-device mps")
    if args.indic_device != "cpu" and not args.indic:
        parser.error("--indic-device requires --indic")
    if args.indic and args.verify:
        parser.error("The serial reference excludes optional names")
    if args.api and args.verify:
        parser.error("Use the SDK for parity checks with the benchmark schema")
    run(args)
