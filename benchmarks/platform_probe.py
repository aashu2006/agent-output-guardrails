"""Offline CPU comparison on synthetic sets. Prints only aggregate results."""
import argparse
from collections import Counter
import json
import platform
from pathlib import Path
from time import perf_counter

from benchmarks import entity_cases, india_cases
from benchmarks.india_ner import indic_detector, peak_mib, percentile, sdk_detector
from agent_output_guardrails.checks.organization_context import filter_organizations


def measure(detector, cases):
    latency = []
    counts = [Counter(), Counter()]
    for group, marked in cases:
        text = marked.replace("[", "").replace("]", "")
        expected = {(marked.index("["), marked.index("]") - 1)} if "[" in marked else set()
        start = perf_counter()
        spans = detector(text)
        adjusted = filter_organizations(text, spans)
        latency.append((perf_counter() - start) * 1000)
        for totals, values in zip(counts, (spans, adjusted)):
            actual = set(values)
            totals.update(tp=len(expected & actual), fp=len(actual - expected), fn=len(expected - actual),
                          company_errors=int(group == "company" and bool(actual)))
    for totals in counts:
        totals["precision"] = totals["tp"] / max(1, totals["tp"] + totals["fp"])
        totals["recall"] = totals["tp"] / max(1, totals["tp"] + totals["fn"])
    return dict(samples=len(latency), raw=counts[0], contextual=counts[1],
                p95_ms=percentile(sorted(latency), .95), peak_mib=peak_mib())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", help="Omit for the standard spaCy detector")
    args = parser.parse_args()
    print(platform.platform(), platform.machine(), platform.python_version())
    if args.folder:
        import torch
        print("torch", torch.__version__)
    detector = indic_detector(args.folder) if args.folder else sdk_detector()
    for text in ("Hello.", "Please call Priya.", "नाम: सीमा राय"):
        detector(text)
    for name, cases in (("original", india_cases.challenge), ("fresh", entity_cases.challenge),
                        ("holdout", entity_cases.holdout), ("support", entity_cases.support),
                        ("payments", entity_cases.payment_holdout)):
        print(name, json.dumps(measure(detector, cases())), flush=True)
