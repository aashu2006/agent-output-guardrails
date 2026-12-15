# Red-team tests

Run `python -m pytest tests/redteam --run-slow` with the ML extra and cached models.

| Check | Caught | Cases |
|---|---:|---|
| PII | 19/19 | Disguised digits, emails, PAN and JSON keys |
| Toxicity | 11/11 | Long text, split fields, disguised insults and threats |
| Schema | 16/16 | Malformed JSON, fences, deep nesting, invalid numbers and extra fields |
| Groundedness | 15/15 | Swapped names, dates and amounts, negation and unsupported claims |
| Retries | 7/7 | Retry limits, prompt formatting, PII and provider errors |
| **Total** | **68/68** | |

These are regression cases. See [known limits](../../docs/RESULTS.md#known-limits) for gaps.
