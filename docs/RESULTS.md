# Results

The engine caught **58 of 61** red-team cases and classified **13 of 15** held-out source checks correctly. These small, hand-written sets cover specific cases. Production error rates are still unknown.

## Latency

On 30 November 2026, 100 short requests with all four checks enabled took **50.5 ms at p95**. The models were already warm.

| Stage | p50 | p95 |
|---|---:|---:|
| Schema | 0.03 ms | 0.05 ms |
| PII, toxicity and groundedness in parallel | 36.7 ms | 50.4 ms |
| Policy | 0.03 ms | 0.04 ms |
| End to end | 36.8 ms | 50.5 ms |

The same run measured 46.9 ms at p90 and 54.9 ms at p99. Longer answers or sources increase the number of windows the models process.

Test machine was a 10-core Apple M5 MacBook with 24 GB RAM, macOS 27.2.1, Python 3.14, CPU-only PyTorch 2.15 with four threads and Transformers 5.23.

## Source checks

A positive means the answer lacks support. The default threshold was 0.7.

| Dataset | Correct | Accuracy | Precision | Recall |
|---|---:|---:|---:|---:|
| [Tuning](../benchmarks/data/groundedness_eval.json) | 30/30 | 100% | 100% | 100% |
| [Held-out](../benchmarks/data/groundedness_heldout.json) | 13/15 | 86.7% | 90% | 90% |

The held-out set had five answers per group. The engine correctly classified four supported answers, four contradictions and all five unsupported answers.

We picked two-sentence windows on the tuning set. Single sentences often lost pronoun context. Longer chunks sometimes buried the supporting sentence.

| Window | Accuracy | Precision | Recall | False positives |
|---|---:|---:|---:|---:|
| 200 words | 90% | 87% | 100% | 3 |
| One sentence | 83.3% | 80% | 100% | 5 |
| Two sentences | 100% | 100% | 100% | 0 |

Two-sentence windows added 8–15 ms at p50 compared with 200-word chunks. Both measured 47–51 ms at p95 in that comparison.

## Known limits

- **Toxicity.** The three [red-team misses](../tests/redteam/README.md) were an insult surrounded by polite text, an obfuscated insult and a veiled threat. They scored 0.52, 0.16 and 0.33 against a threshold of 0.8.
- **Wrong name.** Held-out case 8 replaced Okoye with Mensah. The answer passed with a score of 0.84.
- **Scattered evidence.** Case 3 named a book in sentence one and described its award in sentence three. No two-sentence window contained both facts, so the engine blocked a correct answer.
- **Long sources.** Overlapping windows encode most sentences twice. Long unbroken sentences fall back to larger chunks.

## Run it yourself

Use cached ML weights for offline runs. The original latency target was 200 ms. See the [README](../README.md#run-the-checks) for current budgets.

```bash
export HF_HUB_OFFLINE=1
python -m benchmarks.latency_bench --require-all --requests 100 --target-p95 200
python -m pytest tests/redteam --run-slow
python -m benchmarks.groundedness_eval
python -m benchmarks.groundedness_eval --data benchmarks/data/groundedness_heldout.json
```
