# Changelog

## 0.2.0 · Unreleased

### Before upgrading

- **Check your PII settings.** Only categories in `pii_categories` get redacted. Retry prompts still scrub all categories from the previous answer.
- **Supply a source** when groundedness is on. Both text and JSON block without one. Set `groundedness_on_missing_source="skip"` to match the playground.
- **Check your config.** Unknown fields, checks or categories, empty lists and thresholds outside 0–1 now raise errors. Schema-only policies need a schema.

### What changed

- Blank text blocks. Short numeric replies like “90 days” get checked.
- If no claims can be checked, the engine retries when possible or blocks. Even a greeting can trigger this. No score is assigned.
- Read `decision.metadata["checks"][name]["status"]` for coverage. Skipped checks have `passed=None` and no score. See [all statuses](docs/LLD.md#decisions).
- The playground opens on **Check a response** and handles older results without a status.
- The benchmark exits with an error if it misses its latency budget. Use `--core-only` for schema and PII or `--require-all` for all four checks.
