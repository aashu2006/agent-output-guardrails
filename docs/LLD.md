# Technical reference

[Response flow](HLD.md) · [Default settings](../config/default.yaml) · [Run locally](README.md#run-the-checks)

## Decisions

`GuardrailEngine.validate()` checks one answer. Pass `schema=MyModel` to override the schema for that call only. Each checker returns a `GuardrailResult`. The policy combines these into a `Decision` with an action, reason, output, timings and metadata.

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

[SchemaValidator](../src/agent_output_guardrails/checks/schema.py) tries raw JSON first. If parsing fails, it can extract one fenced block. Multiple fences, duplicate keys and nonfinite numbers fail. Pydantic then validates the result. Error summaries omit rejected values.

Use [build_model](../src/agent_output_guardrails/schema_builder.py) for dynamic schemas. It accepts a field map like `{"name":"str","age":"int?"}` or a subset of JSON Schema.

- Field maps support scalars, lists, dictionaries and nested objects. A trailing `?` makes a field optional.
- JSON Schema supports enums, nullable types, arrays and objects. References and `anyOf` or `oneOf` raise `SchemaSpecError`.
- Limits are 50 fields, 5 levels and 10,000 characters.

## Personal data

[PIIScanner](../src/agent_output_guardrails/checks/pii.py) checks enabled categories. Overlapping [secret matches](../src/agent_output_guardrails/checks/secret_patterns.py) are merged first. They take priority over other identifiers. Labelled bank and personal details precede contact matches. A phone match supersedes a shorter employee or customer ID starting at the same position. International numbers, IPv6 and labelled VPAs precede legacy patterns to avoid partial matches. Person names run last.

| Category | What matches | Replacement |
|---|---|---|
| Private key (optional, `private_key`) | Labelled values and PEM private key blocks. A missing footer masks through the end. | `[REDACTED_PRIVATE_KEY]` |
| Connection string (optional, `connection_string`) | Labelled database URLs, common database URIs with credentials and selected server strings with passwords | `[REDACTED_CONNECTION_STRING]` |
| API key (optional, `api_key`) | Assignments, fields such as `SERVICE_API_KEY`, selected key prefixes | `[REDACTED_API_KEY]` |
| Access token (optional, `access_token`) | Labelled tokens, client secrets, bearer values, JWT-like strings and selected token prefixes | `[REDACTED_ACCESS_TOKEN]` |
| One-time code (optional, `otp`) | 4–8 digits with OTP, one-time password or verification code context | `[REDACTED_OTP]` |
| Password (optional, `password`) | Password, passwd or pwd assignments and fields | `[REDACTED_PASSWORD]` |
| PIN (optional, `pin`) | 4–6 labelled digits | `[REDACTED_PIN]` |
| Card security code (optional, `cvv`) | 3–4 digits labelled CVV, CVC, CVV2 or CVC2 | `[REDACTED_CVV]` |
| Bank account (optional, `bank_account`) | Labelled 9–18 digits, optionally separated by spaces or hyphens. Includes JSON fields like `bank_account` and `account_number`. | `[REDACTED_BANK_ACCOUNT]` |
| Birth date (optional, `dob`) | A birth label or field and a valid calendar date with a four-digit year | `[REDACTED_DOB]` |
| Address (optional, `address`) | A labelled building number with a unit, street or locality marker and an optional street continuation followed by a city/postcode line | `[REDACTED_ADDRESS]` |
| Customer ID (optional, `customer_id`) | Labelled customer, cust or client ID or number | `[REDACTED_CUSTOMER_ID]` |
| Employee ID (optional, `employee_id`) | Labelled employee, emp or staff ID or number | `[REDACTED_EMPLOYEE_ID]` |
| UPI | Selected handles such as `@upi`, `@ybl` or `@kotak` and labelled VPAs with a single handle | `[REDACTED_UPI]` |
| GSTIN | Common 15-character PAN-based form | `[REDACTED_GSTIN]` |
| IFSC | Four letters, zero and six alphanumeric characters | `[REDACTED_IFSC]` |
| Driving licence | State, office, year and seven digits | `[REDACTED_DL]` |
| Passport | Letter and seven digits alone or after a passport label | `[REDACTED_PASSPORT]` |
| Card | 13–19 digits passing Luhn | `[REDACTED_CARD]` |
| Aadhaar | Three groups of four digits | `[REDACTED_ID]` |
| Phone | Ten digits with common Indian prefixes and separators, or a + prefix with 8–15 digits in supported groups | `[REDACTED_PHONE]` |
| Email | Standard and disguised forms like “a at b dot com” | `[REDACTED_EMAIL]` |
| PAN | Five letters, four digits and a letter. Mixed case needs a holder code or nearby keyword. | `[REDACTED_ID]` |
| IP | Four dotted numeric groups or a parsed IPv6 literal. Brackets, ports and interface suffixes stay visible. | `[REDACTED_IP]` |
| Person (optional, `person_name`) | English model PERSON spans, including a contextual second pass for selected mixed-language phrases | `[PERSON_NAME]` |

[Enable optional categories](README.md#personal-data). ID values support ASCII letters, digits, hyphens and underscores. They must include a digit and start and end with a letter or digit. International phone formats and UPI handles have limited coverage. A 12-digit order ID can match Aadhaar.

These patterns flag possible identifiers. They do not verify registration or cover every format. See the [RBI IFSC description](https://www.rbi.org.in/CommonPerson/english/scripts/FAQs.aspx?Id=274) and [GSTIN structure](https://cga.gov.in/DownloadPDF.aspx?filenameid=1908#page=189).

The scanner ignores invisible characters while matching and replaces spans in the original text. For JSON, it scans keys, string values and text around fences. Extra matches in the raw response count as `undeclared`.

## Toxicity

[ToxicityScanner](../src/agent_output_guardrails/checks/toxicity.py) runs `unitary/toxic-bert` on each JSON string value or the raw answer. It uses 64-token windows with 16 tokens of overlap. Without tokenizer offsets it uses 48 words with 12 words of overlap.

For long replies the scanner also scores short sentences. It keeps the original text and scores variants of words with digit substitutions. A separate rule checks for a location claim followed closely by implied harm. It can block below the model threshold and sets `implied_threat` without changing the score.

The highest score across labels and windows wins. A score of 0.8 or higher blocks by default. Unknown labels trigger a checker error.

## Groundedness

[GroundednessChecker](../src/agent_output_guardrails/checks/groundedness.py) checks whether the source supports each extracted claim.

1. Split text into sentences and strip leading filler. Skip questions, chatter and fragments under four words unless the fragment contains a number at a word boundary.
2. Split the source into overlapping two-sentence windows. With no chunk cap, the default checker also considers three sentences when the first and third share terms with the claim and the third starts with a likely reference. Long sentences fall back to 200-word chunks with 40 words of overlap.
3. Rank windows with `all-MiniLM-L6-v2`. Keep the top three per claim. A candidate needs 0.35 cosine similarity unless the claim is a short quantity or price found verbatim. Reject conflicting quantities, prices and likely name swaps before scoring.
4. Score support with `cross-encoder/nli-deberta-v3-xsmall`. Each claim gets its best window score, or zero if no window qualified.
5. Use the lowest claim score for the answer. The default passing score is 0.7.

With zero claims, the result is unverified and has no score. For partial coverage, compare `claims_evaluated`, `sentences_total` and `sentences_skipped` in `counts`.

## Embedding cache

Set `cache_source_embeddings=True` in `PolicyConfig` when many answers reference the same document. It defaults to off.

The built-in embedder keeps one set of up to 128 source vectors in memory. A digest of the ordered windows identifies a match. Changes to the source or selected context can cause a miss. Larger sets bypass the cache. Each answer still gets embedded and checked.

The cache stores no raw text. Treat embeddings as sensitive and keep engines separate across trust boundaries. After requests finish, call `engine.groundedness_check.clear_source_cache()` to drop the vectors. An injected checker manages its own cache.

## Worker lifetime

PII runs inline. Each engine shares up to two workers across requests for toxicity and groundedness, even when only one model check is enabled. Use the engine as a context manager or call `close()` once callers finish. Closing releases workers and clears the engine’s own cache.

## Retries and providers

[run()](../src/agent_output_guardrails/engine.py) needs a provider implementing `complete(prompt, **kwargs) -> str`. The default budget allows three calls to `complete`, including the first. Each retry checks the new response from scratch.

The [repair prompt](../src/agent_output_guardrails/reask.py) includes the original prompt, policy feedback, and any supplied source. It also includes the previous answer scrubbed with the 11 default rules unless any optional PII category is configured. In that case it omits the previous answer. It rewrites section-like headers in feedback, previous answers and source text. Review prompts and sources before sending them to a provider.

- `FakeProvider` returns scripted answers in order and records call history.
- `GeminiProvider` needs the `llm` extra and an API key. It can retry timeouts and server errors or switch models within one call. See [provider rules](../src/agent_output_guardrails/providers.py).

Provider exceptions block the answer. The final decision records retries used in `metadata["attempts"]` and elapsed seconds in `timings["total_run"]`.

## Logs

Set `log_decisions: true` and configure an INFO handler on `agent_output_guardrails.decisions`. Each attempt logs a JSON record with the request ID, mode, attempt, action, failed checks, reason codes and timings in milliseconds. Toxicity blocks include an incident ID.

Use an opaque request ID. Keep prompts, answers, sources and personal data out of logs. See [logging tests](../tests/test_logging.py).
