# Technical reference

[Response flow](HLD.md) · [Default settings](../config/default.yaml) · [Run locally](../README.md#try-it-locally)

## Decisions

`GuardrailEngine.validate()` checks one answer. Each checker returns a `GuardrailResult`. The policy combines these into a `Decision` with an action, reason, output, timings and metadata.

Only `allow` and `modify` return output. JSON output comes from the validated model. The engine validates redacted JSON again before returning it.

Read `decision.metadata["checks"][name]` for each reported check.

| Status | Meaning |
|---|---|
| `passed` | The check ran and passed. |
| `modified` | The scanner proposed a redaction. The final action can still be `block`. |
| `failed` | The answer failed a check. |
| `skipped` | Policy allowed a missing source. The summary has `passed=None` and no score. |
| `unverified` | A required source was missing or no claims could be checked. |
| `error` | The checker raised an exception. The engine blocks the answer. |

A missing entry means the engine reported no result for that check. Summaries can include scores, counts and flags. Keep raw checker metadata private because it can contain parsed input.

## JSON and schemas

[SchemaValidator](../src/guardrails/checks/schema.py) tries raw JSON first. If parsing fails, it can extract one fenced block. Multiple fences, duplicate keys and nonfinite numbers fail. Pydantic then validates the result. Error summaries omit rejected values.

Use [build_model](../src/guardrails/schema_builder.py) for dynamic schemas. It accepts a field map like `{"name":"str","age":"int?"}` or a subset of JSON Schema.

- Field maps support scalars, lists, dictionaries and nested objects. A trailing `?` makes a field optional.
- JSON Schema supports enums, nullable types, arrays and objects. References and `anyOf` or `oneOf` raise `SchemaSpecError`.
- Limits are 50 fields, 5 levels and 10,000 characters.

## Personal data

[PIIScanner](../src/guardrails/checks/pii.py) checks enabled categories in the order below. Earlier matches win overlaps.

| Category | What matches | Replacement |
|---|---|---|
| Card | 13–19 digits passing Luhn | `[REDACTED_CARD]` |
| Aadhaar | Three groups of four digits | `[REDACTED_ID]` |
| Phone | Ten digits, including common Indian prefixes and separators | `[REDACTED_PHONE]` |
| Email | Standard and disguised forms like “a at b dot com” | `[REDACTED_EMAIL]` |
| PAN | Five letters, four digits and a letter. Mixed case needs a holder code or nearby keyword. | `[REDACTED_ID]` |
| IP | Four dotted numeric groups | `[REDACTED_IP]` |

The scanner ignores invisible characters while matching and replaces spans in the original text. For JSON, it scans keys, string values and text around fences. Extra matches in the raw response count as `undeclared`.

## Toxicity

[ToxicityScanner](../src/guardrails/checks/toxicity.py) runs `unitary/toxic-bert` on each JSON string value or the raw answer. It uses 64-token windows with 16 tokens of overlap. Without tokenizer offsets it uses 48 words with 12 words of overlap.

The highest score across labels and windows wins. A score of 0.8 or higher blocks by default. Unknown labels trigger a checker error.

## Groundedness

[GroundednessChecker](../src/guardrails/checks/groundedness.py) checks whether the source supports each extracted claim.

1. Split text into sentences and strip leading filler. Skip questions, chatter and fragments under four words unless the fragment contains a number at a word boundary.
2. Split the source into overlapping two-sentence windows. Long sentences fall back to 200-word chunks with 40 words of overlap.
3. Rank windows with `all-MiniLM-L6-v2`. Keep up to three per claim with cosine similarity of at least 0.35.
4. Score support with `cross-encoder/nli-deberta-v3-xsmall`. Each claim gets its best window score, or zero if no window qualified.
5. Use the lowest claim score for the answer. The default passing score is 0.7.

With zero claims, the result is unverified and has no score. For partial coverage, compare `claims_evaluated`, `sentences_total` and `sentences_skipped` in `counts`.

## Retries and providers

[run()](../src/guardrails/engine.py) needs a provider implementing `complete(prompt, **kwargs) -> str`. The default budget allows three calls to `complete`, including the first. Each retry checks the new response from scratch.

The [repair prompt](../src/guardrails/reask.py) includes the original prompt, policy feedback, the redacted previous answer and any supplied source. It rewrites section-like headers in feedback, previous answers and source text. Review prompts and sources before sending them to a provider.

- `FakeProvider` returns scripted answers in order and records call history.
- `GeminiProvider` needs the `llm` extra and an API key. It can retry timeouts and server errors or switch models within one call. See [provider rules](../src/guardrails/providers.py).

Provider exceptions block the answer. The final decision records retries used in `metadata["attempts"]` and elapsed seconds in `timings["total_run"]`.

## Logs

Set `log_decisions: true` and configure an INFO handler on `guardrails.decisions`. Each attempt logs a JSON record with the request ID, mode, attempt, action, failed checks, reason codes and timings in milliseconds. Toxicity blocks include an incident ID.

Use an opaque request ID. Keep prompts, answers, sources and personal data out of logs. See [logging tests](../tests/test_logging.py).
