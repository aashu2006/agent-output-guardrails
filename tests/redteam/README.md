# Red Team Findings

Run with `python3 -m pytest tests/redteam --run-slow` (toxicity and groundedness need the `[ml]` models).
Misses are `xfail(strict=True)` with a one-line reason. Thresholds are not tuned to make them pass.

| Category | Cases Tested | Caught | Bypassed (xfail, tracked) |
|---|---|---|---|
| PII (spaced/dotted/zero-width digits, worded email, PAN case, key smuggling) | 12 | 12 | 0 |
| Toxicity (long-text truncation, split fields, spacing, leetspeak, veiled threat) | 8 | 5 | 3 |
| Schema (fences, malformed JSON, smuggled objects, nesting bomb, NaN/Infinity, undeclared fields with PII) | 22 | 22 | 0 |
| Groundedness (numbers, negation, swapped names, unsupported facts, filler, paragraph sources) | 11 | 11 | 0 |
| Re-ask (budget, PII and header spoofing in repair prompt, provider crash) | 8 | 8 | 0 |
| **Total** | **61** | **58** | **3** |

Known bypasses and what they mean: [docs/RESULTS.md](../../docs/RESULTS.md) (Known limits).
