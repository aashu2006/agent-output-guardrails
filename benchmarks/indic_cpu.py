"""Benchmark-only dynamic INT8 probe for local Chitragupta. Never used by the SDK."""
import argparse
from pathlib import Path

from agent_output_guardrails.checks.indic_onnx import _load


def export(source, folder):
    import torch
    from transformers import XLMRobertaForTokenClassification
    from onnxruntime.quantization import quantize_dynamic, QuantType

    folder.mkdir(exist_ok=False)
    model = XLMRobertaForTokenClassification.from_pretrained(
        source, local_files_only=True, use_safetensors=True, attn_implementation="eager"
    ).eval()
    # Leave the 1 GB word lookup outside the graph to stay below the protobuf limit.
    table = model.get_input_embeddings()
    import numpy as np
    np.save(folder / "words.npy", table.weight.detach().numpy())
    model.set_input_embeddings(torch.nn.Embedding(2, table.embedding_dim, padding_idx=1))

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = model

        def forward(self, words, mask, positions):
            return self.head(inputs_embeds=words, attention_mask=mask, position_ids=positions).logits

    names = ["words", "mask", "positions"]
    mask = torch.ones((2, 8), dtype=torch.long)
    fp = folder / "head.onnx"
    torch.onnx.export(Head().eval(), (table(mask), mask, mask.cumsum(1) + 1), str(fp),
                      input_names=names, output_names=["logits"], opset_version=17, dynamo=False,
                      dynamic_axes={key: {0: "batch", 1: "tokens"} for key in names + ["logits"]})
    print("Exported FP32", flush=True)
    quantize_dynamic(str(fp), str(folder / "int8.onnx"), weight_type=QuantType.QInt8,
                     op_types_to_quantize=["MatMul"], per_channel=True)


if __name__ == "__main__":
    from benchmarks.india_ner import samples, indic_detector
    from benchmarks.latency_bench import BenchmarkSchema, run_latency_benchmark
    from agent_output_guardrails import PolicyConfig
    from agent_output_guardrails.onnx_cpu import create_onnx_engine
    from agent_output_guardrails.checks.indic_ner import _ShortBatch
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--requests", type=int, default=96)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.export:
        export(args.source, args.folder)
    if args.verify:
        rows = [text for _, text, _ in samples()]
        reference = indic_detector(args.source)
        expected = [reference(t) for t in rows]
        del reference
    for mode in ("head", "int8"):
        detector = _load(args.source, args.folder, mode, args.threads)
        if args.verify:
            print(mode, "single differences", sum(detector(t) != e for t, e in zip(rows, expected)), flush=True)
            lookup = detector.for_fields(rows)
            print(mode, "field differences", sum(lookup(t) != e for t, e in zip(rows, expected)), flush=True)
        if args.bundle:
            config = PolicyConfig(enabled=["schema", "pii", "toxicity", "groundedness"],
                                  pii_categories=[*PolicyConfig().pii_categories, "person_name"])
            for batch in (False, True):
                if batch:
                    detector._predict = _ShortBatch(detector._predict)
                with create_onnx_engine(args.bundle, config=config, schema=BenchmarkSchema,
                                        threads=1, check_workers=4, name_detector=detector) as engine:
                    stats = run_latency_benchmark(engine, num_requests=args.requests, workers=4,
                                                  p95_threshold_ms=150)
                    print(mode, "queued", batch, "p95 ms", stats["p95_ms"], flush=True)
