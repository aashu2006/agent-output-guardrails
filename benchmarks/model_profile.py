"""Profile warmed local model calls on the single-caller reference workload."""
from functools import wraps
from time import perf_counter

from benchmarks.latency_bench import BENCH_SOURCE, SYNTHETIC_PAYLOADS, build_engine, percentile


def profile(engine, requests=100):
    samples = {}

    def timed(label, fn):
        samples[label] = []

        @wraps(fn)
        def measure(*args, **kwargs):
            start = perf_counter()
            value = fn(*args, **kwargs)
            samples[label].append(1000 * (perf_counter() - start))
            return value

        return measure

    toxicity = engine.toxicity_check
    ground = engine.groundedness_check
    classifier = toxicity._get_classifier()
    embedder = ground._get_embedder()
    nli = ground._get_nli()
    # Preserve the tokenizer attribute used to window longer inputs.
    wrapper = timed("toxicity", classifier)
    wrapper.tokenizer = classifier.tokenizer
    toxicity._classifier = wrapper
    ground._embedder = timed("embedding", embedder)
    ground._nli_classifier = timed("entailment", nli)
    try:
        for i in range(len(SYNTHETIC_PAYLOADS) + requests):
            if i == len(SYNTHETIC_PAYLOADS):
                for values in samples.values():
                    values.clear()
            result = engine.validate(SYNTHETIC_PAYLOADS[i % len(SYNTHETIC_PAYLOADS)], source=BENCH_SOURCE)
            if any(check["error"] for check in result.metadata["checks"].values()):
                raise RuntimeError("Check failed during profiling")
    finally:
        toxicity._classifier = classifier
        ground._embedder = embedder
        ground._nli_classifier = nli
    return samples


if __name__ == "__main__":
    engine, _, disabled = build_engine()
    with engine:
        if disabled:
            raise SystemExit(f"Missing models: {list(disabled)}")
        for stage, values in profile(engine).items():
            values.sort()
            if values:
                print(f"{stage}: {len(values)} calls, p50 {percentile(values, .5):.2f} ms, "
                      f"p95 {percentile(values, .95):.2f} ms")
            else:
                print(f"{stage}: no calls")
