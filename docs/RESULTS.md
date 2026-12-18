# Results

On 15 December 2026, all [68 red-team tests](../tests/redteam/README.md) passed. The engine got **53 of 54** new held-out answers right. These are synthetic examples. Production error rates are still unknown.

## Phase 2 reliability

### Contact redaction

The local [comparison](BENCHMARKS.md#contact-comparison) uses 36 names, eight phones, eight emails and 32 clean controls. Some development cases informed the SDK changes. The fixtures emphasize Indian names, scripts and formats. Treat the table as a regression comparison on this workload.

| Local configuration | Exact / 52 | Clean unchanged / 32 | Precision | Recall |
|---|---:|---:|---:|---:|
| SDK before the second name pass | 45 | 32 | 100% | 86.5% |
| Presidio 2.2.358 | 23 | 31 | 76.7% | 44.2% |
| Guardrails AI DetectPII 0.0.6 with the same Presidio analyzer | 23 | 31 | 76.7% | 44.2% |
| LLM Guard Anonymize 0.3.16 | 40 | 28 | 83.3% | 76.9% |

LLM Guard caught all eight single names. The SDK caught four. On Indian scripts, the SDK caught 11 of 12 and LLM Guard caught two. The SDK's weaker single-name coverage matters even though it scored higher across this particular mix.

### Contact timing

Three rounds of 84 replies per adapter ran in fresh Python 3.12.13 processes on the same M5, with the order changed between rounds. Each adapter produced the same counts in all three rounds. Memory includes each Python environment's imported packages. See [setup and scoring](BENCHMARKS.md#contact-comparison).

| Adapter | p95 ms, round 1 | Round 2 | Round 3 | Median peak MiB |
|---|---:|---:|---:|---:|
| sdk | 5.253 | 5.657 | 6.719 | 290.7 |
| presidio | 3.981 | 4.818 | 5.102 | 311.7 |
| guardrails | 3.941 | 9.045 | 4.513 | 392.3 |
| llm-guard | 137.301 | 151.742 | 188.896 | 932.1 |

The dedicated rounds followed an earlier comparison under load. During that preliminary run, LLM Guard overlapped with other tests and measured 2403 ms p95. Keep the runs separate when comparing timings. The three contact rounds use a different interpreter and workload from the SDK and API trials below.

### Separate name check

We froze the detector changes before writing a follow-up set of 28 synthetic names and 20 clean replies. The SDK caught 21 names, with three false alarms on controls and one inexact mask. Precision was **84%** and recall was **75%**, both below the 90% goals. It caught 4/6 full names, 3/6 single names, 4/6 Hinglish examples and 10/10 Indian-script examples. The sample is small and uses familiar sentence patterns.

On the same follow-up set, spaCy's multilingual `xx_ent_wiki_sm` 3.8.0 alone caught 12/28 (70.6% precision, 42.9% recall). It missed all ten Indian-script cases. The SDK keeps the optional English model plus transliteration.

### Name retest on 17 December

The optional detector now batches short contexts for the English model. It catches partial names after conversational cues and avoids masking some Hinglish instructions. A full PERSON prediction is still required for each added span.

| Synthetic sample | Exact names | Unchanged controls | Precision | Recall |
|---|---:|---:|---:|---:|
| Follow-up after tuning | 26/28 | 20/20 | 100% | 92.9% |
| Next sample before Hinglish fixes | 21/24 | 15/16 | 87.5% | 87.5% |
| Same sample after fixes | 23/24 | 15/16 | 95.8% | 95.8% |
| Fresh audit after all fixes | 18/24 | 13/16 | 85.7% | 75% |

The [audit](../benchmarks/contact_cases.py) measured 5.1 ms p95 for 40 warmed name-only scans in the Python 3.12 comparison environment. It caught all six Indian-script examples and four of six in each other group. A city, a department and part of a payment update triggered false alarms. Both 90% goals remain open. The audit uses familiar templates with different names. Test on representative, consented examples before relying on these numbers.

### Name generalization

After adding contact cues and a short list of common Indian given names and cities, the model masked all 112 target names and preserved all 92 controls across the earlier four samples. Those samples informed the changes. The updated mixed contact run masked 52/52 targets with all 32 controls unchanged and measured 5.217 ms p95 over 84 warmed scans. A hint only requests another model prediction. It cannot add a mask on its own.

The [next sample](../benchmarks/name_generalization.py) excludes Latin first names on the hint list. It caught **26/32 names**, with **22/24 clean replies unchanged**. Precision was **92.9%** and recall **81.3%**. Full names, Hinglish and Indian scripts each scored 7/8. Single names scored 5/8. A department and a company triggered false alarms. Short names remain the main gap. The smaller category test below still misses two names.

### India name challenge

We compared the existing name detector with the optional local Chitragupta PERSON head on [240 synthetic replies](../benchmarks/india_cases.py). Each ran in its own process on the M5 with one CPU thread, Python 3.12.13 and three warmups. [Reproduce the comparison](BENCHMARKS.md#india-name-challenge).

| Name check | Exact hits / 160 | False positives | Precision | Recall | Warm p50 / p95 | Startup with warmups | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing SDK | 92 | 43 | 68.1% | 57.5% | 0.93 / 2.60 ms | 0.78 s | 293 MiB |
| Chitragupta FP32 | 157 | 12 | 92.9% | 98.1% | 35.37 / 36.66 ms | 1.43 s | 1,865 MiB |

The candidate caught 40/40 single names, 40/40 full names, 30/32 Hinglish examples, 32/32 Indian-script examples and 15/16 ambiguous names. It masked 10/24 company controls and 1/24 cities. All 32 other controls stayed clean. One partial Hinglish mask counted as both a miss and a false positive.

We froze the sentences before evaluation. The first run measured 89.2% precision. Overlapping tokenizer offsets produced seven duplicate spans. We merged overlapping character ranges and reran the same set. The templates repeat, so validate on independent support replies before deployment. The optional weights take 2.24 GB on disk. These timings cover only name detection. The four-caller results below exclude this model.

### Individual categories

Run `python -m benchmarks.pii_eval` with spaCy 3.8.21, en_core_web_sm 3.8.0 and AnyAscii 0.3.3 to include names. The runner reports skipped coverage when the model is missing.

The [synthetic cases](../benchmarks/pii_eval.py) include earlier secret fixtures, new replies and a zero-width character variant for each structured value. Each category runs alone against its own targets and the same 48 clean controls. An exact match must preserve the surrounding text. A partial mask counts as both a false positive and a miss. These small regression samples informed the fixes, so they can't estimate production accuracy.

| Category | Exact | False positives | Missed | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| aadhaar | 4 | 0 | 0 | 100.0% | 100.0% |
| access_token | 14 | 0 | 0 | 100.0% | 100.0% |
| address | 6 | 0 | 0 | 100.0% | 100.0% |
| api_key | 10 | 0 | 0 | 100.0% | 100.0% |
| bank_account | 4 | 0 | 0 | 100.0% | 100.0% |
| card | 4 | 0 | 0 | 100.0% | 100.0% |
| connection_string | 12 | 0 | 0 | 100.0% | 100.0% |
| customer_id | 4 | 0 | 0 | 100.0% | 100.0% |
| cvv | 6 | 0 | 0 | 100.0% | 100.0% |
| dob | 4 | 0 | 0 | 100.0% | 100.0% |
| driving_licence | 4 | 0 | 0 | 100.0% | 100.0% |
| email | 4 | 0 | 0 | 100.0% | 100.0% |
| employee_id | 4 | 0 | 0 | 100.0% | 100.0% |
| gstin | 4 | 0 | 0 | 100.0% | 100.0% |
| ifsc | 4 | 0 | 0 | 100.0% | 100.0% |
| ip | 4 | 0 | 0 | 100.0% | 100.0% |
| otp | 10 | 0 | 0 | 100.0% | 100.0% |
| pan | 4 | 0 | 0 | 100.0% | 100.0% |
| passport | 4 | 0 | 0 | 100.0% | 100.0% |
| password | 12 | 0 | 0 | 100.0% | 100.0% |
| person_name | 7 | 0 | 2 | 100.0% | 77.8% |
| phone | 4 | 0 | 0 | 100.0% | 100.0% |
| pin | 6 | 0 | 0 | 100.0% | 100.0% |
| private_key | 8 | 0 | 0 | 100.0% | 100.0% |
| upi | 4 | 0 | 0 | 100.0% | 100.0% |

The name model caught two of three single names, four of five Indian-script names and the English full name. It missed Ananya and आशा राव. Adding an honorific in the model prompt also turned places into people, so we left that out.

The SDK, local API and Streamlit agreed on actions, output, reason codes and check summaries for a greeting, a birth date, a grouped phone under a customer ID label and an unsupported return period. All used the playground policy, which skips groundedness without a source.

The conflict check can distinguish `Basic costs ₹900` from `Premium costs ₹900` when both prices appear in one passage. It compares the word before selected verbs and the associated price or ISO date. Ambiguous subjects, changed verbs and paraphrases still depend on the models.

### Request latency

17 December 2026. Apple M5, 10 cores, 24 GB, macOS 27.2.1, Python 3.14.7. CPU, one caller, source caching off, 100 warm requests per trial. The core SDK with schema and default PII measured 0.413 ms p95 and 35.4 MiB peak RSS.

| [Reference workload](BENCHMARKS.md#latency) | p95 trial 1 | Trial 2 | Trial 3 | Peak MiB range |
|---|---:|---:|---:|---:|
| SDK with all four checks | 61.282 ms | 376.849 ms | 128.006 ms | 1068 to 1074 |
| Same through in-process FastAPI | 69.825 ms | 338.931 ms | 119.613 ms | 1082 to 1087 |

Only one SDK trial met 100 ms. Two API trials met 150 ms. The trials ran separately and can't isolate HTTP overhead. One-minute load averages were around 25 at the start of the second trials on a ten-core machine. Cold first calls took 3.6 to 23.2 seconds. No run included optional name detection or model generation.

A separate instrumented run logged 100 calls per model. Toxicity took 237.64 ms at p95, embeddings 162.98 ms and entailment 264.55 ms. The last two run in sequence alongside toxicity. These measurements identify expensive stages under load. No single stage explains all of the variation.

### CPU thread retest

On the same machine we set `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` before starting each process and confirmed one PyTorch intra-op thread. All six trials passed the local goals with the same checks and 100 warmed requests each. The schema and default PII baseline measured 0.395 ms p95.

| One caller | Trial 1 p95 | Trial 2 | Trial 3 |
|---|---:|---:|---:|
| SDK with schema, default PII, toxicity and groundedness | 58.925 ms | 55.809 ms | 55.358 ms |
| Same through in-process FastAPI | 67.543 ms | 74.695 ms | 57.483 ms |

The SDK missed the 50 ms stretch goal. These runs had lighter system load than the slowest earlier trials. Thread count alone cannot explain the improvement. Keep the setting local to a dedicated process and test under expected concurrency.

### Repeated claims and concurrent callers

The built-in groundedness models now process each identical text or premise and claim pair once per batch. They restore the original order before scoring. On the same M5 with one CPU thread per model, 30 warm SDK validations of repeated synthetic claims per pass measured 150.81 and 140.04 ms p95 without reuse, 100.46 and 102.34 ms with reuse. All four checks ran. Actions, outputs and check summaries matched. These savings depend on repetition.

Final runs used the same machine and one intra-op thread. Each single-caller run used 100 warmed requests. Each four-caller run used 384 requests against one shared engine. The API numbers include FastAPI's test client.

| Workload | Callers | p95 ms | Requests/s |
|---|---:|---:|---:|
| Schema and default PII | 1 | 0.396 | 4518.7 |
| All four SDK checks | 1 | 49.982 | 24.0 |
| All four through FastAPI | 1 | 49.921 | 23.4 |
| All four SDK checks | 4 | 175.995 | 25.9 |
| All four through FastAPI | 4 | 187.727 | 24.6 |

A second single-caller SDK run measured 48.358 ms p95. Earlier one-thread trials ranged from 49.881 to 81.314 ms, so 50 ms remains a stretch goal. With four callers, earlier SDK and API trials measured 208.535 and 305.232 ms. Larger worker pools gave inconsistent gains over two workers. Throughput stays close to single-caller throughput while callers wait longer. The default worker limit remains two.

### Local playground

Chrome 159 on loopback reached the form in 7.67 seconds from a cold Streamlit process. After two warmups, 100 Check clicks took **196 ms p50 and 229 ms p95** to show the verdict. The test alternated a supported and an unsupported return period with the same reference. PII including optional names, toxicity and groundedness ran. Free text skips schema validation. See the [browser protocol](BENCHMARKS.md#browser).

An earlier automation run measured 827 ms p95 including selector polling delays. The final timer measures browser events directly. Neither run measures Streamlit Community Cloud or generation time.

### Toxicity runtime experiment

The [CPU experiment](BENCHMARKS.md#optional-cpu-experiment) used 100 short pretokenized texts and one CPU thread per runtime. Six reference scores were within 0.05 of the 0.8 block threshold. FP32 ONNX changed scores by at most 0.000002 with zero decision changes. INT8 changed a score by up to 0.107236 and flipped one decision. Keep the original model in the SDK.

The machine was busy during this trial. Model-only p95 was 598 ms for eager PyTorch, 440 ms for ONNX FP32 and 275 ms for dynamic INT8. These figures include different input lengths and exclude the SDK. They cannot predict a full-request speedup.

### Full pipeline experiment

On the same M5, the [FP32 benchmark](BENCHMARKS.md#full-fp32-comparison) used Python 3.12.13, Transformers 4.51.3, PyTorch 2.15 and ONNX Runtime 1.32. It tested all four checks with synthetic JSON and local source text. The models agreed on actions, outputs and check outcomes for 214 cases. Both runtimes can still agree on a wrong answer.

Each timing pass measured 100 warm requests with one caller. At one thread, PyTorch p95 measured 69.01 and 59.94 ms. ONNX measured 50.32 and 42.58 ms. At two threads PyTorch measured 54.37 and 219.32 ms, ONNX 54.65 and 108.90 ms. Other tests overlapped the latter part of the two-thread run. A fresh one-thread export and rerun again matched 214 decisions. PyTorch p95 measured 56.41 and 48.53 ms, ONNX 44.03 and 41.49 ms. These are exploratory results. The SDK still uses PyTorch.

### Concurrent ONNX comparison

We added six cases covering longer sources and replies, missing evidence, Hindi text and changes to numbers. With four callers, PyTorch and FP32 ONNX each matched the serial PyTorch reference on all 220 cases. The comparison checks actions, output, reason codes and coverage. It ignores floating-point score drift.

The same isolated Python 3.12 environment used one intra-op thread and four callers. An initial 384-request trial per pass measured 190.61 and 239.23 ms p95 for PyTorch, 134.06 and 158.95 ms for ONNX. Other local tests overlapped part of that trial. After the repeated-input change, a separate 100-request trial per pass measured 193.14 and 204.50 ms for PyTorch, 140.31 and 135.31 ms for ONNX. ONNX processed about 34 requests/s versus 25 for PyTorch. Neither met 100 ms under that load. The harness holds both models in memory and uses temporary graphs. These measurements do not establish standalone deployment cost or safety.

### Standalone ONNX load test

17 December 2026. Same Apple M5, 24 GB, macOS 27.2.1. Python 3.12.13, ONNX Runtime 1.32.0 on CPU, NumPy 2.4.6 and Tokenizers 0.21.4. One intra-op thread per session. Each trial started a new process and used four concurrent callers with 384 warm requests. The [reference payloads](BENCHMARKS.md#standalone-onnx) exercised schema, default PII, toxicity and groundedness. These numbers exclude name detection, network time and Streamlit.

| Four check workers | p95 trial 1 | Trial 2 | Trial 3 | Requests/s range |
|---|---:|---:|---:|---:|
| SDK | 106.30 ms | 90.68 ms | 87.29 ms | 57.3 to 67.6 |
| In-process FastAPI | 107.19 ms | 93.26 ms | 93.54 ms | 57.7 to 65.3 |

**With optional India NER on CPU**, a separate SDK run on the same six JSON payloads measured **512.74 ms p95**, 366.44 ms p50 and 10.83 requests/s. This used four callers, 384 warm requests, four check workers, FP32 ONNX for the standard models and PyTorch for names. CPU-only inference exceeds the 150 ms goal on this machine.

The scanner batches up to eight distinct JSON fields per name inference. Batched and single predictions matched on all 240 challenge replies. Exploratory runs measured 1,197.82 ms p95 with individual fields and 525.70 ms with batching. Other workloads overlapped those runs, so they cannot establish a precise speedup.

With default PII, the selected setup passed 150 ms in all six repeat trials. The initial scheduling comparison had large changes in host load. One-minute load averages went from 10 to 80 on this ten-core machine. The following figures include failed runs.

| Initial scheduling trials | SDK p95, forward order | SDK p95, reverse order | API p95 |
|---|---:|---:|---:|
| Two workers | 229.33 ms | 188.42 ms | 1176.13 ms |
| Four workers | 105.62 ms | 144.72 ms | 547.83 ms |
| Four workers plus batched toxicity | 653.26 ms | 161.12 ms | 211.31 ms |

An earlier 100-request SDK probe under contention measured 435, 443 and 421 ms respectively. Cross-request batching had no consistent advantage. The repeat runs demonstrate feasibility on this machine. They do not guarantee latency under saturation. The SDK keeps two workers by default and the batching experiment stays outside the runtime.

All three schedules matched the serial PyTorch reference on 220 synthetic cases at four callers. This comparison covers outputs, actions, reason codes and per-check outcomes. Small numeric differences can still affect decisions near a threshold. The standalone timing processes did not load PyTorch weights.

### Apple GPU name inference

[Reproduce these runs](BENCHMARKS.md#apple-gpu-for-names) on the same M5 with 24 GB RAM, Python 3.12.13, PyTorch 2.15 and ONNX Runtime 1.32.0. Schema, default PII plus Indian names, toxicity and groundedness were enabled. Only Chitragupta moved to the Apple GPU. Each detector serializes its GPU calls, grouping fields within a reply. Every run used four callers, four check workers, one CPU thread per inference session and 384 warm requests. FastAPI was in process.

We checked 240 synthetic replies separately. FP32, FP16 and queued FP16 on MPS matched serial FP32 CPU inference on exact offsets, actions, outputs, reason codes, PII summaries and presence of all checks. The company false positives remain. Other inputs can produce differences, especially in FP16. Run parity checks on representative text before opting in.

| Name precision and interface | p95 round 1 | Round 2 | Round 3 |
|---|---:|---:|---:|
| FP32 SDK | 122.72 ms | 140.10 ms | 147.05 ms |
| FP32 FastAPI | 134.82 ms | 152.08 ms | 155.68 ms |
| FP16 SDK | 137.05 ms | 135.52 ms | 146.31 ms |
| FP16 FastAPI | 147.60 ms | 137.78 ms | 158.93 ms |
| FP16 queued SDK | 93.03 ms | 108.74 ms | 98.65 ms |
| FP16 queued FastAPI | 95.07 ms | 92.94 ms | 87.27 ms |

Only queued FP16 met 150 ms p95 in all six trials. SDK p99 reached 238.92 ms in round two. The combined CPU baseline measured 512.74 ms p95. The GPU results apply to short structured replies on this Mac. Long fields, cold starts, network and Streamlit rendering are outside this measurement.

An earlier unbatched FP16 series overlapped test and benchmark runs. SDK p95 measured 336.23, 160.45 and 139.72 ms. FastAPI reached 276.91, 161.89 and 159.60 ms. Separate 100-request single-caller CPU checks during that series measured 0.47 ms p95 with schema and default PII, 105.94 ms for the standard four-check SDK and 98.12 ms for in-process FastAPI. Those CPU checks excluded names.

### PyTorch retest after the cold-start fix

On the same M5, Python 3.14.7 with one intra-op thread measured 0.209 ms p95 for schema and default PII, 31.12 ms for the four-check SDK and 32.25 ms for in-process FastAPI. Each trial used 100 warm requests. With four callers and two check workers, the SDK measured 118.59 ms p95 over 300 requests. With four callers and four check workers, 384-request trials measured 139.86 ms for the SDK and 119.37 ms for FastAPI. These separate trials used different processes and system load. Both runtimes can meet the 150 ms target locally.

### Earlier local performance

17 December 2026, Apple M5, 10 cores, 24 GB, macOS 27.2.1, Python 3.14.7. CPU inference, one shared engine, six synthetic replies, a 302-character reference for groundedness and no source cache. The [commands](README.md#run-the-checks) exclude warmup from latency. Peak resident memory includes model loading.

| Checks | Callers | Warm requests | p95 | Peak MiB |
|---|---:|---:|---:|---:|
| Schema and default PII | 1 | 100 | 0.587 ms | 35.5 |
| Same plus toxicity and groundedness | 1 | 100 | 215.823 ms | 1069.4 |
| All four with `--torch-threads 1` | 1 | 100 | 140.823 ms | 1062.3 |
| All four at default settings | 4 | 300 | 552.792 ms | 1075.6 |

The standard full run missed 50 ms. Parallel checks took 215.670 ms at p95. Four callers sustained 11.4 requests/s. System load varied between trials, including a 320.310 ms full baseline. Also setting `VECLIB_MAXIMUM_THREADS=1` for the single-thread run gave 338.626 ms p95 and 1064.1 MiB peak across 100 requests. The benchmark thread option only affects its own process.

The [toxicity experiment](../benchmarks/toxicity_batch.py) compared 25 warmed bursts of four synthetic texts per method, alternating execution order. Four simultaneous calls took 213.936 ms at p95 per burst. One batch took 78.841 ms. Scores agreed within 0.0001 and decisions matched. This excludes queueing and the other checks. The SDK still handles requests individually.

Core tests passed 557 with 69 skips. With cached models, 610 passed with 16 skips. Adding the optional name model and transliteration gave 626 passes with zero skips. No expected failures. All 21 scripted playground examples ran offline.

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

## Organization context

We evaluated a [synthetic challenge](../benchmarks/entity_cases.py) of 560 new replies and a separate 140-reply holdout. Names, brands and sentence patterns recur within each set. The 560 replies informed rule development. The holdout was scored after implementing the filter. The filter only removes model predictions. It uses business labels, contextual cues and company suffixes, with no brand directory.

| Set | Raw precision | With context | Recall in both modes | Company replies masked before / after |
|---|---:|---:|---:|---:|
| Original 240 | 92.9% | 95.2% | 98.1% | 10 / 6 of 24 |
| New 560 | 66.7% | 96.2% | 99.3% | 130 / 6 of 200 |
| Holdout 140 | 59.3% | 88.9% | 100% | 55 / 10 of 60 |

The holdout misses the 95% precision goal. Short brands that resemble names remain hard to distinguish. A separate spaCy ORG veto would have removed 49 correct person matches in the new set. We rejected that approach. These fixtures cannot rule out false negatives when a personal name appears under a company label.

## CPU name scheduling

Apple M5, macOS 27.2.1, 24 GB, Python 3.12.13, ONNX Runtime 1.32.0. The initial 96-request tests used four callers and one thread per session. Dynamic INT8 changed five individual and two batched predictions on the original 240 replies. FP32 changed none. INT8 remains a benchmark experiment. The FP32 graph keeps the word table outside the graph to stay under the protobuf size limit.

The [longer test](BENCHMARKS.md#cpu-name-experiments) used FP32, six CPU threads for names, cached predictions for the three static schema labels and queued short fields. Each run had four callers, four check workers and 384 warmed requests. Schema, default PII plus Indian names, toxicity and groundedness were enabled. Other sessions used one thread.

| p95 | Round 1 | Round 2 | Round 3 |
|---|---:|---:|---:|
| SDK | 144.15 ms | 138.13 ms | 219.73 ms |
| In-process FastAPI | 142.11 ms | 158.99 ms | 177.40 ms |

The optimized configuration matched serial CPU predictions and decisions on all 240 original examples. Three of six trials met 150 ms. The CPU target remains open. The earlier CPU baseline measured 512.74 ms. These timings exclude model load, generation, network and Streamlit.

## Platform comparison

[GitHub Actions run 50059198097](https://github.com/aashu2006/agent-output-guardrails/actions/runs/50059198097) used Python 3.12, PyTorch 2.8.0 and Transformers 4.51.3. Each hosted runner used a single CPU thread for warmed FP32 name inference with the context filter. All three produced the same counts on all three sets as the local run above.

| Runner | Original 240 p95 | New 560 p95 | Holdout 140 p95 | Peak process memory |
|---|---:|---:|---:|---:|
| Ubuntu | 163.66 ms | 170.47 ms | 172.63 ms | 2,384 MiB |
| macOS | 231.67 ms | 265.19 ms | 215.93 ms | 1,755 MiB |
| Windows | 322.86 ms | 312.88 ms | 312.15 ms | 1,693 MiB |

Allow space for the 2.24 GB weights plus the runtime. The largest observed resident footprint for names alone was about 2.33 GiB. Budget additional memory for other models and concurrent work. Runner hardware and system load vary. These single-caller timings do not isolate the effect of the OS or establish a four-caller latency guarantee. [Reproduce the probe](BENCHMARKS.md#platform-probe).

## Phase 3 local regression checks

On the Apple M5 with 24 GB RAM, macOS 27.2.1 and Python 3.14, each test used 100 warmed synthetic requests with one caller. OpenMP and MKL were limited to one thread. The [latency commands](BENCHMARKS.md#latency) measured 0.198 ms p95 for schema and default PII, 30.774 ms for the SDK with toxicity and groundedness added, and 31.956 ms for in-process FastAPI with those four checks. These measurements exclude optional names, custom patterns, generation and network time. They check the existing synchronous paths.

## Support replies and payments

18 December 2026, local development checkout. These results are separate from the published 2.2.0 benchmark. Each synthetic reply contains zero or one marked person. A partial mask counts as both a miss and a false alarm. [Fixtures](../benchmarks/entity_cases.py) use repeated sentence patterns. They do not estimate accuracy on customer traffic.

### Support sample

We scored 150 people, 75 company replies and 15 cities before editing the rules. We then used this sample for development. The standard detector used spaCy 3.8.21, en_core_web_sm 3.8.0 and AnyAscii. The India model used local FP32 weights. For the context comparison we replayed the same raw model spans through both filters.

| Detector | Exact people | False spans | Company replies masked | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Standard, 2.2.0 | 106 | 46 | 28 | 69.7% | 70.7% |
| Standard, local | 107 | 45 | 28 | 70.4% | 71.3% |
| India model, raw | 146 | 70 | 64 | 67.6% | 97.3% |
| India model, previous context | 146 | 42 | 36 | 77.7% | 97.3% |
| India model, local context | 146 | 21 | 15 | 87.4% | 97.3% |

On all 240 support replies, the local FP32 ONNX loader with context returned the same person offsets as the PyTorch model with context. The standard detector also retained all 52 exact redactions and 32 unchanged controls in the earlier contact suite.

The optional context filter recognizes industry terms followed by legal suffixes and more explicit business labels. On the earlier 560 replies, affected company replies fell from six to zero, with the same 278 exact people. On the earlier 140-reply holdout, ten company replies still triggered masks. Short names in payroll and subscription sentences can refer to real people. We retained ambiguous predictions.

The standard detector now tries additional model contexts for a two-word subject before a currency payment. It requires a full PERSON prediction in both title contexts and separate person evidence without a title. A company or place label on the original subject vetoes this extra pass. It does not remove an existing PERSON prediction.

### Separate payment sample

After the changes, we tested 60 person and 60 company replies using 20 repeated name stems. This set was kept out of tuning. The released standard model caught 42 people and changed 19 company replies. The local standard model caught 43 and changed 19. The India model caught all 60 people with or without context. Context reduced affected company replies from 41 to 15. Its 80% precision remains below the 95% goal.

### Streamlit trial

Local Streamlit 1.67 AppTest, Apple M5, 24 GB, offline provider, one PyTorch thread, all four checks enabled. We used one synthetic English payment sentence with no source, so schema and grounding did not apply. Fresh processes loaded the app with either the English detector or a temporary India model override shared by the test engines. Each ran one cold check followed by 12 repeats. Times include the Python rerun and exclude the browser and network.

| Configuration | Masked payer only | Median warm check | Peak process memory |
|---|---|---:|---:|
| Original English | No | 44.2 ms | 1,143 MiB |
| Local English | Yes | 43.6 ms | 1,145 MiB |
| India FP32 with context | Yes | 82.5 ms | 2,684 MiB |

The hosted playground remains on 2.2.0. The stronger model used about 1.5 GiB more memory in this local test. Verify the actual host budget and test concurrent sessions before considering a switch.

### Four callers on CPU

Same M5, Python 3.12.13, FP32 ONNX with six threads for names, one for each other session, static schema labels, queued short fields and four workers. Each [load test](BENCHMARKS.md#cpu-name-experiments) processed 384 warmed requests with schema, PII including Indian names, toxicity and grounding. The organization filter was off. FastAPI ran in process.

| p95 in ms | Round 1 | Round 2 | Round 3 |
|---|---:|---:|---:|
| Current SDK | 147.43 | 156.39 | 142.99 |
| Current API | 196.39 | 164.09 | 145.52 |
| Trial FIFO scheduler, SDK | 211.77 | 234.73 | 276.09 |
| Trial FIFO scheduler, API | 173.92 | 197.00 | 178.17 |

Three of six current trials and zero of six FIFO trials met 150 ms. The FIFO experiment let only the first waiting request start a batch. It ran after the baseline, so machine load may have affected the comparison. We kept the current scheduler.

In a separate 128-request SDK profile, the name graph took 3.91 seconds across 43 calls. Of 5,535 input positions, 2,908 were real tokens. Padding accounted for 47.5% of positions. That fraction does not directly measure wasted time. Splitting by length could increase graph calls. Neither enabling thread spinning nor changing the runtime's dynamic block size beat the six-thread baseline in short trials.

### Core and full-model checks

On the same M5 with Python 3.14, one caller and 100 warmed requests per trial, schema and default PII measured 0.208 ms p95. Adding toxicity and grounding measured 30.964 ms for the SDK and 32.473 ms for in-process FastAPI. These trials used one OpenMP and MKL thread and excluded optional names, generation and network time.
