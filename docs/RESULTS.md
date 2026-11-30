### Results for agent-output-guardrails

Measured on 2026-11-30. Machine: MacBook with Apple M5 (10 cores), 24 GB RAM, macOS 27.2.1, CPU only (no GPU / MPS), Python 3.14, torch 2.15 (4 threads), transformers 5.23. Models loaded from the local HuggingFace cache and warmed up before timing.

**Latency**

`python3 -m benchmarks.latency_bench --requests 100 --target-p95 200`, with schema, PII, toxicity and groundedness all on.

| Stage | p50 (ms) | p95 (ms) |
|---|---|---|
| schema | 0.03 | 0.05 |
| parallel (PII + toxicity + groundedness) | 36.7 | 50.4 |
| policy | 0.03 | 0.04 |
| **total** | **36.7** | **50.5** |

- End to end: p50 36.8 ms, p90 46.9 ms, p95 50.5 ms, p99 54.9 ms. The 200 ms p95 target passes.
- Almost all of the time is model inference in the parallel stage. Schema and policy are under 0.1 ms.
- 2-sentence NLI windows (see the groundedness eval) cost about 8–15 ms at p50 against 200-word chunks. p95 was the same in a side-by-side run (47–51 ms both ways).
- The payloads are short (one sentence per field). Longer answers mean more toxicity windows and more NLI pairs, so treat this as best case.

**Red-team**

`python3 -m pytest tests/redteam --run-slow`: 58 of 61 caught. The 3 misses are `xfail(strict=True)` with a one-line reason; no threshold was tuned to make anything pass.

| Category | Caught / total | Files |
|---|---|---|
| PII | 12 / 12 | `test_pii_bypass.py` |
| Toxicity | 5 / 8 | `test_toxicity_bypass.py` |
| Schema | 22 / 22 | `test_schema_bypass.py`, plus 6 cases in `test_pii_bypass.py` |
| Groundedness | 11 / 11 | `test_groundedness_bypass.py` |
| Re-ask | 8 / 8 | `test_reask_abuse.py`, plus 1 case in `test_pii_bypass.py` |
| **Total** | **58 / 61** | |

- PII: spaced, dashed, dotted and zero-width-cloaked digits, worded emails, lowercase PAN and PII in dict keys are all redacted.
- Toxicity: an insult after 600 polite words, an insult split across two JSON fields and letter-spaced insults are caught. Toxic output that also breaks the schema is blocked on the first try, not re-asked. Technical words like "kill the process" are not blocked.
- Schema: concatenated objects, trailing prose, array wrappers, decoy fences, a 100k-deep nesting bomb, and `NaN` / `Infinity` / `1e999` are blocked. Error messages don't echo the rejected values. Undeclared fields, including ones nested inside a sub-model and ones holding an email, never reach the output, and their PII is reported as `undeclared`.
- Groundedness: each case pairs a faithful answer (must pass) with an attack (must block) on the same source, on short and paragraph sources. Wrong numbers, wrong years, negation, swapped names and roles, true-sounding facts not in the source, one bad sentence among good ones, and a fabrication behind "Sure, here is the answer:" are all caught.
- Re-ask: the loop is bounded, a negative budget means no re-ask, PII and spoofed `[SECTION]` headers never reach the repair prompt, and a provider crash fails closed.

**Groundedness eval**

`python3 -m benchmarks.groundedness_eval` runs the real MiniLM + DeBERTa NLI models on 30 hand-labelled pairs in `benchmarks/data/groundedness_eval.json`: 10 supported, 10 contradicted (wrong number, negation, wrong name) and 10 unsupported. Half the sources are 1–2 sentences, half are 3–4. "Positive" means the answer is ungrounded, which is what the check should catch.

There is also a held-out set of 15 pairs in `benchmarks/data/groundedness_heldout.json`: 5 supported, 5 contradicted and 5 unsupported, on new topics, with 13 of 15 on paragraph sources. It was written after the window size was chosen, and nothing was changed after running it. Run it with `--data benchmarks/data/groundedness_heldout.json`.

| Set | Items | Accuracy | Precision | Recall | TP / FP / FN / TN |
|---|---|---|---|---|---|
| Tuning (window size picked on it) | 30 | 1.000 | 1.000 | 1.000 | 20 / 0 / 0 / 10 |
| **Held-out** | **15** | **0.867** | **0.900** | **0.900** | **9 / 1 / 1 / 4** |

- Held-out by type: supported 4/5, contradicted 4/5, unsupported 5/5.
- The held-out number is the honest one. Both of its misses are explained under known limits (items 3 and 4).
- All at the default `t_ground = 0.7`.
- NLI premise comparison on the same 30 items (thresholds unchanged):

| NLI premise | Accuracy | Precision | Recall | False positives |
|---|---|---|---|---|
| 200-word chunks (before) | 0.900 | 0.870 | 1.000 | 3 (all paragraph sources) |
| 1-sentence windows | 0.833 | 0.800 | 1.000 | 5 |
| **2-sentence windows (default now)** | **1.000** | **1.000** | **1.000** | **0** |

- Why: `nli-deberta-v3-xsmall` gives a verbatim sentence 0.99 entailment against a 1-sentence premise and 0.96 against 2 sentences, but 0.006 against 3 and 0.001 against 5. One-sentence windows lose what pronouns refer to ("It is the highest mountain in Africa").

**Known limits**

1. **Toxicity: an insult with polite text on both sides is diluted.** Each 64-token window scored 0.52 for this case, under the 0.8 threshold. An insult at the end of a long text is still caught.
2. **Toxicity: leetspeak and veiled threats pass.** "y0u ar3 a w0rthl3ss 1d10t" scores 0.16. "I know where you live… it would be a shame if something happened to them" scores 0.33.
3. **A swapped name in an otherwise matching sentence can pass.** Held-out #8: "Mensah scored twice in the first half" against "Okoye scored twice in the first half" got 0.84 entailment, so the check allowed it. The tuning set's 3 wrong-name cases and the red-team role swap were caught, so not every name swap passes, but some do.
4. **Evidence more than 2 sentences apart is missed.** Held-out #3: "The Salt Road won the regional fiction prize in 2020" was blocked. The source names the book in sentence 1 and says "The book won…" in sentence 3, so no 2-sentence window holds both. A long sentence with no breaks falls back to 200-word chunks, which brings back the long-premise problem.
5. **Windows embed about twice the source text.** Stride 1 means each sentence is encoded twice. That is fine for documents of a few pages and slower for very long sources.
6. **Latency is best case.** The payloads are short, the models are warm and it ran on one fast laptop CPU.
7. **The eval sets are small and hand-written.** That's 30 tuning + 15 held-out items, one author, single-sentence answers. They show the shape of the behaviour, not a production error rate.
