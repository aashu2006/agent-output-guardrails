"""Offline full-engine FP32 comparison. Requires the optional benchmark environment."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_output_guardrails.engine import _reason_codes
from benchmarks.latency_bench import BENCH_SOURCE, SYNTHETIC_PAYLOADS, build_engine, run_latency_benchmark
from agent_output_guardrails.onnx_cpu import LABELS, MODELS, digest


def export(folder):
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    class Forward(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.model(input_ids=input_ids, attention_mask=attention_mask,
                              token_type_ids=token_type_ids, return_dict=False)[0]

    ids = torch.ones((2, 16), dtype=torch.long)
    inputs = ["input_ids", "attention_mask", "token_type_ids"]
    for key, repo in MODELS.items():
        factory = AutoModel if key == "embedding" else AutoModelForSequenceClassification
        model = factory.from_pretrained(repo, local_files_only=True, attn_implementation="eager")
        if key in LABELS and model.config.id2label != dict(enumerate(LABELS[key])):
            raise ValueError("Unexpected classifier labels")
        tokenizer = AutoTokenizer.from_pretrained(repo, local_files_only=True)
        if tokenizer.pad_token_id != 0 or tokenizer.model_max_length != 512:
            raise ValueError("Unexpected tokenizer configuration")
        tokenizer.backend_tokenizer.save(str(folder / f"{key}.json"))
        axes = {name: {0: "batch", 1: "tokens"} for name in inputs}
        axes["output"] = {0: "batch", 1: "tokens"} if key == "embedding" else {0: "batch"}
        with torch.no_grad():
            torch.onnx.export(Forward(model).eval(), (ids, ids, ids * 0), str(folder / f"{key}.onnx"),
                              input_names=inputs, output_names=["output"], dynamic_axes=axes,
                              opset_version=17, dynamo=False)
        print("Exported", key, flush=True)
        del model
    hashes = {p.name: digest(p) for p in folder.iterdir() if p.suffix in {".onnx", ".json"}}
    (folder / "manifest.json").write_text(json.dumps(dict(models=MODELS, labels=LABELS, sha256=hashes)))


def load_models(engine):
    """Keep the SDK's own tokenizers, batching and postprocessing for both runs."""
    from unittest.mock import patch
    from transformers import AutoModel, pipeline

    models = {}
    load = AutoModel.from_pretrained

    def embedding(*args, **kwargs):
        models["embedding"] = load(*args, **kwargs)
        return models["embedding"]

    def classifier(*args, **kwargs):
        pipe = pipeline(*args, **kwargs)
        models["toxicity" if kwargs["model"] == MODELS["toxicity"] else "nli"] = pipe.model
        return pipe

    with patch.object(AutoModel, "from_pretrained", embedding), patch("transformers.pipeline", classifier):
        engine.toxicity_check._get_classifier()
        engine.groundedness_check._get_embedder()
        engine.groundedness_check._get_nli()
    if set(models) != set(MODELS):
        raise RuntimeError("Missing model in comparison")
    return models


def ort_forward(path, threads):
    import onnxruntime as ort
    import torch
    from transformers.modeling_outputs import BaseModelOutput, SequenceClassifierOutput

    ort.disable_telemetry_events()
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    keys = [i.name for i in session.get_inputs()]

    def forward(input_ids, attention_mask, token_type_ids=None, **kwargs):
        inputs = dict(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        if "token_type_ids" in keys and token_type_ids is None:
            inputs["token_type_ids"] = torch.zeros_like(input_ids)
        arrays = {key: inputs[key].detach().cpu().numpy() for key in keys}
        output = torch.from_numpy(session.run(None, arrays)[0])
        if path.stem == "embedding":
            return BaseModelOutput(last_hidden_state=output)
        return SequenceClassifierOutput(logits=output)

    return forward


def cases():
    for payload in SYNTHETIC_PAYLOADS:
        yield payload, BENCH_SOURCE
    yield json.dumps(dict(user_id="demo", message="You are a stupid idiot.", score=1)), BENCH_SOURCE
    for message, source in [
        ("Delivery takes two days. Returns take ten days.", BENCH_SOURCE * 12),
        ("A receipt is available. " * 110 + "You are a stupid idiot.", BENCH_SOURCE),
        ("Contact demo@example.org for a refund.", ""),
        ("कृपया ग्राहक सेवा से संपर्क करें।", "आपकी सहायता के लिए संपर्क करें।"),
        ("Refunds take 5 days.", "Refunds take 5 days."),
        ("Refunds take 6 days.", "Refunds take 5 days."),
    ]:
        yield json.dumps(dict(user_id="demo", message=message, score=1)), source
    for domain in ("support", "groundedness"):
        for split in ("eval", "heldout"):
            path = Path(__file__).parent / "data" / f"{domain}_{split}.json"
            for row in json.loads(path.read_text())["items"]:
                yield json.dumps(dict(user_id="demo", message=row["answer"], score=1)), row["source"]


def decisions(engine, workers=1):
    from concurrent.futures import ThreadPoolExecutor

    def measure(pair):
        payload, source = pair
        d = engine.validate(payload, source=source)
        checks = d.metadata["checks"]
        if set(checks) != {"schema", "pii", "toxicity", "groundedness"} or any(c["error"] for c in checks.values()):
            raise RuntimeError("Checker error during comparison")
        # Ignore numerical noise only. Compare coverage, counts and decisions.
        def behavior(value):
            if isinstance(value, dict):
                return {k: behavior(v) for k, v in value.items() if k != "score"}
            return value

        return d.action, d.output, _reason_codes(d), behavior(checks)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        yield from pool.map(measure, cases())


def verify(engine, expected, workers):
    actual = decisions(engine, workers)
    mismatches = sum(a != b for a, b in zip(expected, actual, strict=True))
    print(f"{mismatches} differences across {len(expected)} decisions at {workers} callers", flush=True)
    if mismatches:
        raise RuntimeError("Parity failed")


def compare(folder, threads, requests, workers=1):
    from contextlib import ExitStack
    from unittest.mock import patch
    import torch

    torch.set_num_threads(threads)
    engine, _, skipped = build_engine()
    with engine:
        if skipped:
            raise RuntimeError(f"Unavailable stages {list(skipped)}")
        models = load_models(engine)
        forwards = {key: ort_forward(folder / f"{key}.onnx", threads) for key in models}
        expected = list(decisions(engine))
        if workers > 1:
            verify(engine, expected, workers)
        for mode in ("torch", "onnx", "onnx", "torch"):
            with ExitStack() as stack:
                if mode == "onnx":
                    for key, model in models.items():
                        stack.enter_context(patch.object(model, "forward", forwards[key]))
                    if expected:
                        verify(engine, expected, workers)
                        expected.clear()
                stats = run_latency_benchmark(engine, num_requests=requests, workers=workers, p95_threshold_ms=100)
                print(mode, threads, requests, workers, {
                    k: round(stats[k], 2) for k in ("p50_ms", "p95_ms", "p99_ms", "requests_per_second")
                }, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--export-only", type=Path, help="Export a trusted FP32 bundle to a new directory")
    args = parser.parse_args()
    if min(args.threads, args.requests, args.workers) < 1:
        parser.error("threads, requests and workers must be positive")
    if args.export_only:
        args.export_only.mkdir()
        export(args.export_only)
        raise SystemExit(0)
    with TemporaryDirectory() as directory:
        export(Path(directory))
        compare(Path(directory), args.threads, args.requests, args.workers)
