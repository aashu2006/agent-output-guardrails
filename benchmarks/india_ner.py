"""Measure one local person detector per process on the frozen India challenge."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
from time import perf_counter

from benchmarks.india_cases import challenge
from benchmarks.latency_bench import percentile


def indic_detector(directory):
    """Raw Chitragupta PERSON head on short benchmark texts. No external rules."""
    import torch
    from agent_output_guardrails.checks.indic_ner import load_indic_detector

    torch.set_num_threads(1)
    return load_indic_detector(directory)


def sdk_detector():
    from agent_output_guardrails.checks.pii import _person_spans
    from agent_output_guardrails.checks.name_context import TRANSLITERATION_AVAILABLE

    if not TRANSLITERATION_AVAILABLE:
        raise ValueError("Install the ner extra before comparing")

    def detect(text):
        return [(a, b) for a, b, _ in _person_spans(text)]
    return detect


def samples():
    for group, marked in challenge():
        match = re.search(r"\[([^\[\]]+)\]", marked)
        if match:
            yield group, marked.replace("[", "").replace("]", ""), {(match.start(), match.end() - 2)}
        else:
            yield group, marked, set()


def evaluate(detector):
    counts = defaultdict(Counter)
    timing = []
    for group, text, expected in samples():
        start = perf_counter()
        actual = set(detector(text))
        timing.append(1000 * (perf_counter() - start))
        if any(not 0 <= a < b <= len(text) for a, b in actual):
            raise ValueError("Invalid person offset")
        counts[group].update(tp=len(expected & actual), fn=len(expected - actual),
                             fp=len(actual - expected), tn=int(not expected and not actual))
    total = sum(counts.values(), Counter())
    timing.sort()
    return dict(groups=counts, total=total, samples=len(timing),
                precision=total["tp"] / max(1, total["tp"] + total["fp"]),
                recall=total["tp"] / (total["tp"] + total["fn"]),
                p50_ms=percentile(timing, .5), p95_ms=percentile(timing, .95))


def peak_mib():
    if sys.platform == "win32":
        import psutil
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2**20 if sys.platform == "darwin" else 1024)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--indic", type=Path, help="Local Chitragupta safetensors directory")
    args = parser.parse_args()
    start = perf_counter()
    detect = indic_detector(args.indic) if args.indic else sdk_detector()
    for sample in ("Hello.", "Call Priya Sharma.", "नाम: सीमा राय"):
        detect(sample)
    startup = perf_counter() - start
    report = evaluate(detect)
    print(json.dumps(dict(report, startup_s=startup, peak_mib=peak_mib())))
