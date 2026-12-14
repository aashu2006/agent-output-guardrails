# Results

On 14 December 2026, all [61 red-team tests](../tests/redteam/README.md) passed. The engine got **53 of 54** new held-out answers right. These are synthetic examples. Production error rates are still unknown.

## Source checks

The 207 examples are split across four datasets. Each new scenario pairs one source with a supported answer, a contradiction and an unsupported claim. The new splits use different sources.

| Dataset | Before | Now | False blocks | Misses |
|---|---:|---:|---:|---:|
| [Original tuning](../benchmarks/data/groundedness_eval.json) | 30/30 | 30/30 | 0 | 0 |
| [Original held-out](../benchmarks/data/groundedness_heldout.json) | 13/15 | 15/15 | 0 | 0 |
| [New development](../benchmarks/data/support_eval.json) | 100/108 | 104/108 | 2 | 2 |
| [New held-out](../benchmarks/data/support_heldout.json) | 50/54 | 53/54 | 0 | 1 |

The original misses informed the fixes. Treat that set as regression coverage. On the new held-out set, accuracy was 98.1%, precision 100% and recall 97.2% for detecting ungrounded answers. All four runs had zero checker errors.

## Latency

Warm synthetic requests on Apple Silicon, macOS 27.2.1, Python 3.14.7 and four PyTorch CPU threads. The first full validation took 3.57 seconds with model files on disk. It’s excluded from the table.

| Workload | Requests | p50 | p95 | Requests/s |
|---|---:|---:|---:|---:|
| Schema and PII | 100 | 0.17 ms | 0.38 ms | 4,927 |
| All four checks | 100 | 39.47 ms | 48.89 ms | 24.5 |
| All four, cached source | 100 | 38.01 ms | 48.33 ms | 25.9 |
| All four, four callers | 48 | 160.23 ms | 186.32 ms | 24.9 |
| All four, long source | 18 | 90.29 ms | 108.09 ms | 10.7 |
| All four, long source cached | 18 | 42.67 ms | 51.50 ms | 22.9 |

Before worker reuse, the same short workload measured 51.74 ms p95 and four callers handled 20.1 requests/s. The updated default narrowly met the 50 ms single-caller target. Timing varies with machine load.

A later run with both local servers running measured 0.38 ms p95 for schema and PII and 72.47 ms for all four checks. Each used 100 warm requests on the same Mac. These are engine timings, excluding HTTP overhead. The full check exceeded the 50 ms target.

The long test adds 40 sentences and reuses the same source. Caching helped most here. It defaults to off. Cached and baseline decisions matched on all 207 source checks.

## Known limits

- **Multiple numbers.** The held-out miss assigned March’s observation count to April. Both numbers appeared in the source.
- **Indirect threats.** The new rule looks for a location claim followed by implied harm. Other wording can slip through and quoted threats can trigger a block.
- **Identifiers.** UPI handles use a limited list. A passport-shaped code on its own may be an order number. IFSC and GSTIN redaction can hide useful business details.
- **Long sources.** Extra context can help with pronouns but adds inference work. Changing sources can reduce cache hits.

## Reproduce

```bash
export HF_HUB_OFFLINE=1
python -m benchmarks.groundedness_eval --all
python -m pytest tests/redteam --run-slow
python -m benchmarks.latency_bench --require-all --workers 4 --requests 48
python -m benchmarks.latency_bench --require-all --long-source --requests 18
python -m benchmarks.latency_bench --require-all --long-source --requests 18 --cache-source
```

See the [README](../README.md#run-the-checks) for both latency commands.

<details>
<summary>Earlier measurements · 30 November 2026</summary>

On 30 November 2026, 100 short requests with all four checks enabled took **50.5 ms at p95**. The models were already warm.

| Stage | p50 | p95 |
|---|---:|---:|
| Schema | 0.03 ms | 0.05 ms |
| PII, toxicity and groundedness in parallel | 36.7 ms | 50.4 ms |
| Policy | 0.03 ms | 0.04 ms |
| End to end | 36.8 ms | 50.5 ms |

The same run measured 46.9 ms at p90 and 54.9 ms at p99. Longer answers or sources increase the number of windows the models process.

Test machine was a 10-core Apple M5 MacBook with 24 GB RAM, macOS 27.2.1, Python 3.14, CPU-only PyTorch 2.15 with four threads and Transformers 5.23.

We picked two-sentence windows on the tuning set. Single sentences often lost pronoun context. Longer chunks sometimes buried the supporting sentence.

| Window | Accuracy | Precision | Recall | False positives |
|---|---:|---:|---:|---:|
| 200 words | 90% | 87% | 100% | 3 |
| One sentence | 83.3% | 80% | 100% | 5 |
| Two sentences | 100% | 100% | 100% | 0 |

Two-sentence windows added 8–15 ms at p50 compared with 200-word chunks. Both measured 47–51 ms at p95 in that comparison.

</details>
