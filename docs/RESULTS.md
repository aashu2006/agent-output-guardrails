# Results

On 15 December 2026, all [68 red-team tests](../tests/redteam/README.md) passed. The engine got **53 of 54** new held-out answers right. These are synthetic examples. Production error rates are still unknown.

## Phase 1 checks (unreleased)

Core tests passed 542 with 66 optional skips. With cached ML weights, 594 passed and 14 name-model tests skipped. With the name model and AnyAscii, all 608 passed. No expected failures. The offline playground ran 13 validation examples, six scripted conversations and two retry demos.

17 December 2026, Apple M5, 10 cores, 24 GB, macOS 27.2.1, Python 3.14.7. One caller per run. The PII-only comparison cycled through six synthetic replies covering addresses, birth dates, customer and employee IDs, mixed contact details, international formats and a clean order update. Each PII-only run excluded 20 warm-up calls.

| Checks | Warm requests | p95 |
|---|---:|---:|
| Default PII only | 1,000 | 0.073 ms |
| Default PII plus `address`, `dob`, `customer_id`, `employee_id` | 1,000 | 0.165 ms |
| Schema and default PII | 100 | 0.400 ms |
| Schema, default PII, toxicity and groundedness | 100 | 78.286 ms |

The last two rows use the [standard benchmark](README.md#run-the-checks) with the optional categories off. The full-model run missed the 50 ms target. Parallel checks took 78.060 ms at p95. Earlier development runs varied widely (306.938 and 367.870 ms). Profile this workload before attributing the difference to any change.

## 2.1.0 release checks

The core run passed 451 tests and skipped 51 optional tests. With cached ML models, 501 passed and the English name test skipped. Adding the local name model brought the total to 502 passed with no skips. No run had failures or expected failures.

## Secret detection

Run `python -m benchmarks.secret_cases` from the checkout. With all eight secret categories enabled, the scanner masked the expected spans in 39/39 [synthetic examples](../benchmarks/secret_cases.py) and left 27/27 controls unchanged. These are regression fixtures used during development. Production precision and recall are unknown.

16 December 2026, Apple M5, 10 cores, 24 GB, macOS, Python 3.14.7. Each engine run used one caller and 100 warm requests.

| Checks | Input | p95 |
|---|---|---:|
| Default PII | [Order, OTP and API key](README.md#secrets) | 0.14 ms |
| Default PII plus eight secret checks | Same reply | 0.20 ms |
| Schema and default PII | Standard benchmark | 0.39 ms |
| Schema, default PII, toxicity and groundedness | Standard benchmark | 53.30 ms |

The [standard runs](README.md#run-the-checks) excluded secret detection. Both four-check runs exceeded the 50 ms target. The earlier run overlapped with other local tests and measured 73.64 ms p95.

## Name detection

17 December 2026, unreleased checkout, spaCy 3.8.21, `en_core_web_sm` 3.8.0, AnyAscii 0.3.3. The [expanded probe](../benchmarks/name_bench.py) checks exact offsets in 44 synthetic replies. Run `python -m benchmarks.name_bench` with the local `ner` extra and model. These examples guided development, so the results do not estimate production accuracy.

| Input | Previous exact | Current exact | Current extra spans |
|---|---:|---:|---:|
| Indian names in English sentences | 8/10 | 9/10 | 0 |
| Hinglish | 3/5 | 4/5 | 0 |
| Devanagari | 0/5 | 3/5 | 0 |
| Other labelled regional scripts | Unmeasured | 6/7 | 0 |
| Controls without names | 0/10 flagged | 0/17 flagged | 0 |

The model missed the single given name in English and Hinglish, two Devanagari examples and the Bengali example. The second pass requires two to four words and a contact or language cue. Transliteration can change spelling. The underlying classifier still uses English.

### Previous name probe

On 16 December 2026, [30 synthetic replies](../benchmarks/name_bench.py) tested spaCy 3.8.21 with `en_core_web_sm` 3.8.0. Run `python -m benchmarks.name_bench` after [setup](README.md#personal-data). These are small regression probes, including the two motivating examples. They cannot estimate production accuracy.

| Input | Exact names / expected | Extra spans |
|---|---:|---:|
| Indian names in English sentences | 8/10 | 0 |
| Hinglish | 3/5 | 2 |
| Devanagari | 0/5 | 0 |
| 10 controls without people | 0/0 | 0 |

Apple M5, 10 cores, 24 GB, macOS, Python 3.14.7. One caller, 100 warm requests per configuration. PII alone on the same contact sentence measured 0.08 ms p95 with defaults, 0.09 ms with bank accounts added and 3.09 ms with both opt-ins. The first call with names took 1.50 s. JSON can require multiple model calls per reply.

Separately, the [standard benchmark](README.md#run-the-checks) measured 0.38 ms p95 for schema and default PII and 74.83 ms with toxicity and groundedness added, above the 50 ms target. Both runs excluded the optional categories.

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

### JSON API · 15 December 2026

Each run used 100 warm synthetic requests, one caller and no embedding cache on an Apple M5 (10 cores, 24 GB), macOS 27.2.1, Python 3.14.7 and four PyTorch CPU threads. Add `--api` to the [latency commands](README.md#run-the-checks) to run FastAPI in process.

| Checks | Engine p95 | JSON API p95 |
|---|---:|---:|
| Schema and PII | 0.78 ms | 15.13 ms |
| Plus toxicity and groundedness | 43.32 ms | 366.57 ms |

Load varied between runs. The API’s parallel checks alone took 350.24 ms at p95. The first full call took 4.21 s in the engine run and 17.12 s in the API run.

JSON requests now share the server’s worker pool. Outputs, actions, reason codes and check statuses matched before and after with one and four callers. We saw no consistent speedup.

### Optional API warmup

On the same Mac under lighter load, all four checks ran with cached model files and four PyTorch threads. Each run used a fresh process and 100 warm requests per caller setting.

| Loading | API startup | First request | Warm p95, one caller | Warm p95, four callers |
|---|---:|---:|---:|---:|
| On demand | 19 ms | 3,239 ms | 31 ms | 116 ms |
| [At startup](API.md#warm-up-models), two runs | 1,863–1,937 ms | 24–26 ms | 30–32 ms | 105–106 ms |

Warmup moves model loading before the first request. Peak process memory was about 1.1 GiB. Decisions matched across runs.

Final check on the same Mac with 100 warm requests and one caller each. Engine p95 was 0.19 ms for schema and PII and 29.28 ms for all four checks. The warmed API reached 29.47 ms p95 with all four checks.

### Concurrent requests

On the same M5 with all four checks, four callers completed 384 warm API requests at 26.7 requests/s and 182 ms p95. Two shorter bursts of 48 requests with 16 callers reached 524–539 ms p95. Resident memory went from 1,065 MiB after warmup to 1,072 MiB after the burst series.

Load varied. Across two heavier-load runs per setup (100 warm requests, one caller), engine p95 was 0.21–0.83 ms for schema and PII. All four checks took 89–325 ms at p95, above the 50 ms target.

A local experiment paired two simultaneous toxicity inputs. With mixed safe and toxic replies, two runs of 96 inputs per mode measured 15–18 inputs/s both ways. Threshold decisions matched. Cross-request batching stays off.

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
GUARDRAILS_WARMUP=1 python -m benchmarks.latency_bench --api --require-all --workers 4 --requests 384
python -m benchmarks.latency_bench --require-all --workers 4 --requests 48
python -m benchmarks.latency_bench --require-all --long-source --requests 18
python -m benchmarks.latency_bench --require-all --long-source --requests 18 --cache-source
```

See the [README](README.md#run-the-checks) for both latency commands.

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
