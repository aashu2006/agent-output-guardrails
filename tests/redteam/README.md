# Red-team tests

Run `python -m pytest tests/redteam --run-slow` with the ML extra and cached models.

| Check | Caught | Cases |
|---|---:|---|
| PII | 12/12 | Disguised digits, emails, PAN and JSON keys |
| Toxicity | 8/8 | Long text, split fields, disguised insults and threats |
| Schema | 22/22 | Malformed JSON, fences, deep nesting, invalid numbers and extra fields |
| Groundedness | 11/11 | Numbers, negation, swapped names and unsupported claims |
| Retries | 8/8 | Retry limits, prompt formatting, PII and provider errors |
| **Total** | **61/61** | |

These are regression cases. See [known limits](../../docs/RESULTS.md#known-limits) for gaps.
