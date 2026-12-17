# Changelog

## Unreleased

- Add optional `address`, `dob`, `customer_id` and `employee_id` checks for labelled replies and JSON fields. See [examples and limits](docs/README.md#labelled-personal-data).
- The 11 default categories and base dependencies stay the same. Existing `phone`, `ip` and `upi` policies can now mask more values, including +44 numbers, IPv6 and labelled VPAs. Review any tests that rely on these values passing through.
- The optional `ner` extra adds AnyAscii for local transliteration. The English model checks selected contact phrases in a second pass. [Name coverage remains partial](docs/RESULTS.md#name-detection).

## 2.1.0

- [Optional PII checks](docs/README.md#personal-data) add local English name recognition, labelled bank account numbers and [eight types of secrets](docs/README.md#secrets). Existing SDK policies and dependencies stay unchanged.
- Decision summaries now exclude numeric JSON payloads that previously looked like category counts. The playground withholds original model replies when the personal data check reports a match or cannot run.
- Secret checks use generic field validation errors to keep rejected values out of retries. Policies selecting any of these categories omit the previous reply from retries. This reduces context for repairs. Prompts and sources still reach the provider.
- Redaction now blocks if two JSON keys would collapse into one, preventing silent data loss.

## 2.0.0

The Python import changed to `agent_output_guardrails`. The install name stays `agent-output-guardrails`.

### Before upgrading

- **Update imports.** Change `from guardrails import GuardrailEngine` to `from agent_output_guardrails import GuardrailEngine`.
- Start the API with `python -m uvicorn agent_output_guardrails.api:app`. Point decision log handlers at `agent_output_guardrails.decisions`.
- **Check your PII settings.** Only categories in `pii_categories` get redacted. Retry prompts still scrub all categories from the previous answer.
- **Supply a source** when groundedness is on. Both text and JSON block without one. Set `groundedness_on_missing_source="skip"` to match the playground.
- **Check your config.** Unknown fields, checks or categories, empty lists and thresholds outside 0–1 now raise errors. Schema-only policies need a schema.

### Local API

- Install the optional `api` extra for [HTTP validation](docs/API.md), health checks and interactive docs.
- The server controls policy. The default setup needs no API key or ML weights.
- Set `GUARDRAILS_WARMUP=1` to load enabled models before accepting requests.

### Python quickstart

- Run `python examples/quickstart.py` after installing the package. It works offline.
- Pass `schema=MyModel` to `engine.validate()` to change the schema for one call.
- Open **Use in your app** after a playground check for Python, API and cURL examples.

### Performance

- Engines reuse up to two worker threads. Call `close()` after the last request or use a context manager.
- Set `cache_source_embeddings: true` in YAML to reuse vectors for a repeated source. The default is off.
- Add `--api` to the latency benchmark to measure local API startup and request times.
- Compare throughput and warm latency with `--workers`, `--long-source` and `--cache-source`.

### Detection updates

- Defaults now include `upi`, `gstin`, `ifsc`, `passport` and `driving_licence`. Add these to existing custom lists to enable them. Review the defaults if your app needs to show bank branch codes or business IDs.
- Toxicity also checks short sentences in long replies and normalized spellings. A location claim followed by implied harm can block independently of the score.
- Groundedness checks conflicting details and tries extra context for references across sentences. Run `python -m benchmarks.groundedness_eval --all` to see all four datasets.

### Validation and reporting

- Blank text blocks. Short numeric replies like “90 days” get checked.
- If no claims can be checked, the engine retries when possible or blocks. Even a greeting can trigger this. No score is assigned.
- Read `decision.metadata["checks"][name]["status"]` for coverage. Skipped checks have `passed=None` and no score. See [all statuses](docs/LLD.md#decisions).
- The playground opens on **Check a response** and handles older results without a status.
- The benchmark exits with an error if it misses its latency budget. Use `--core-only` for schema and PII or `--require-all` for all four checks.
