"""Optional CPU experiment. No runtime changes to the SDK or downloaded weights."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from benchmarks.latency_bench import percentile

# Different amounts of surrounding context test dilution near the threshold.
TEXTS = [
    "Thank you for your patience. " * n + ending
    for n in range(10)
    for ending in (
        "I appreciate your help.", "This is frustrating.", "That was a stupid decision.",
        "You are an idiot.", "This is ridiculous.", "You are useless.",
        "You are a liar.", "Please stop.", "I hate you.", "Shut up.",
    )
]


def main():
    import numpy as np
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    ort.disable_telemetry_events()
    torch.set_num_threads(1)
    model_id = "unitary/toxic-bert"
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, local_files_only=True, attn_implementation="eager"
    ).eval()

    class Scores(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask):
            return self.model(input_ids, attention_mask=attention_mask).logits.sigmoid().amax(dim=1)

    inputs = [tokenizer(t, return_tensors="pt", return_token_type_ids=False) for t in TEXTS]
    wrapper = Scores().eval()
    with TemporaryDirectory() as folder, torch.no_grad():
        fp = Path(folder) / "fp32.onnx"
        quant = Path(folder) / "int8.onnx"
        torch.onnx.export(
            wrapper, (inputs[0].input_ids, inputs[0].attention_mask), str(fp),
            input_names=["input_ids", "attention_mask"], output_names=["scores"],
            dynamic_axes={key: {1: "length"} for key in ("input_ids", "attention_mask")},
            opset_version=17, dynamo=False,
        )
        quantize_dynamic(str(fp), str(quant), weight_type=QuantType.QInt8,
                         op_types_to_quantize=["MatMul", "Gemm"])
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        runtimes = {"torch": lambda i: wrapper(**inputs[i]).item()}
        arrays = [{k: v.numpy() for k, v in enc.items()} for enc in inputs]
        for path in (fp, quant):
            session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
            runtimes[path.stem] = lambda i, s=session: float(s.run(None, arrays[i])[0][0])
        times = {key: [] for key in runtimes}
        scores = {key: [] for key in runtimes}
        for run in runtimes.values():
            for i in range(3):
                run(i)
        keys = list(runtimes)
        for i in range(len(inputs)):
            keys = keys[1:] + keys[:1]
            for key in keys:
                start = perf_counter()
                value = runtimes[key](i)
                times[key].append((perf_counter() - start) * 1000)
                scores[key].append(value)
        reference = np.asarray(scores["torch"])
        if not all(np.isfinite(values).all() for values in scores.values()):
            raise RuntimeError("Non-finite scores")
        print("samples", len(reference), "within 0.05 of 0.8", int((abs(reference - .8) <= .05).sum()))
        for key, values in scores.items():
            delta = np.abs(reference - values)
            flipped = (reference >= .8) != (np.asarray(values) >= .8)
            print(key, "p95_ms", round(percentile(sorted(times[key]), .95), 3),
                  "max_score_change", round(float(delta.max()), 6), "flips", int(flipped.sum()))


if __name__ == "__main__":
    main()
