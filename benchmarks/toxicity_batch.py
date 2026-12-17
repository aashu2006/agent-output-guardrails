"""Compare simultaneous synthetic toxicity calls with one batch per burst."""
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from agent_output_guardrails.checks.toxicity import ToxicityScanner, _batch_scores
from benchmarks.latency_bench import percentile

TEXTS = ("Thanks.", "You are an idiot.", "Your case is closed.", "I hate you.")


def compare(classifier, bursts=25):
    timings = {"separate": [], "batched": []}
    with ThreadPoolExecutor(max_workers=len(TEXTS)) as pool:
        def separate():
            return list(pool.map(lambda text: _batch_scores(classifier([text]), 1)[0], TEXTS))

        def batched():
            return _batch_scores(classifier(list(TEXTS)), len(TEXTS))

        for i in range(bursts + 1):
            methods = (separate, batched) if i % 2 else (batched, separate)
            scores = []
            for method in methods:
                start = perf_counter()
                scores.append(method())
                if i:
                    timings[method.__name__].append((perf_counter() - start) * 1000)
            if any(not abs(a - b) <= 1e-4 or (a >= 0.8) != (b >= 0.8)
                   for a, b in zip(*scores, strict=True)):
                raise RuntimeError("Toxicity batch changed a score or decision")
    return timings


if __name__ == "__main__":
    for mode, times in compare(ToxicityScanner()._get_classifier()).items():
        print(mode, len(times), "bursts of", len(TEXTS), "p95 ms", round(percentile(sorted(times), 0.95), 3))
