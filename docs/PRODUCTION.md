# Validation in a service

These features are available in the Phase 3 checkout. The installed PyPI release has a different API. Run the [offline queue example](../examples/production.py) from the repo root.

```bash
python -m pip install -e ".[patterns]"
python -m examples.production
```

## Async requests

Create one engine per service process and close it after the last request. The example uses the default PII checks. Enable the other checks your service needs explicitly.

```python
from agent_output_guardrails import Action, GuardrailEngine

async def review(engine: GuardrailEngine, candidate: str) -> str | None:
    decision = await engine.avalidate(candidate)
    if decision.action in (Action.ALLOW, Action.MODIFY):
        return decision.output
    return None
```

Enter the engine with `async with GuardrailEngine() as engine` in the service lifespan. For a configured synchronous provider, `await engine.arun(prompt)` includes the same bounded retries as `run`. Both methods move blocking work to threads. Use thread-safe providers and checkers. Set timeouts on provider requests. Cancellation signals workers to stop before picking up more rows or starting another repair. An in-flight call can continue after the await is cancelled.

## Batches

Use `validate_batch(items, concurrency=4)` or `await engine.avalidate_batch(items, concurrency=4)`. Both accept a sequence of strings or `ValidationItem` objects. Each item can supply its own source, schema and opaque request ID. A missing schema inherits the engine schema. Results follow input order. Invalid arguments raise before scheduling. A checker error blocks that item. Validation does not call the provider.

Concurrency is per batch. Limit simultaneous batches at the service boundary. Keep queues bounded and split large jobs into chunks. The engine shares its separate checker pool across requests. Four workers do not imply four model replicas.

## Custom identifiers

Install the `patterns` extra. Configure rules on the server with `PolicyConfig(custom_patterns=[...])` or use a YAML file with the `config` extra.

```yaml
enabled: [schema, pii]
custom_patterns:
  - '\bCASE-[0-9]{6}\b'
  - '\bSHIP-[A-Z]{3}-[0-9]{4}\b'
```

Only load trusted configuration. Never accept client-supplied patterns. Each rule redacts its entire match with `[REDACTED_CUSTOM]`. Matches use normalized text with invisible separators removed. Overlapping custom and built-in matches are redacted together. Counters report `custom` without rule names or matched text. JSON keys and values are scanned. A key collision or failed schema check after masking blocks output. Use strings for identifiers to preserve leading zeros.

Up to 32 rules of 1,024 characters each are supported. Empty patterns and patterns matching the empty string fail at startup. A zero-width result on actual input, or exceeding the regex timeout of 50 ms per rule per scanned string, fails the PII check. This timeout does not limit total request time. Bound payload size, depth and rate. The HTTP endpoint keeps its existing request fields. Custom rules come from the server policy.

## Operations and privacy

- Record `decision.action`, `decision.reason_codes` and timings. Inspect `decision.metadata["checks"]` when present to distinguish skipped, unverified and failed checks. A skipped source check gives no evidence of grounding.
- Treat prompts, sources, decision outputs and low-level checker results as sensitive. Avoid logging their representations. Configure reverse proxies and tracing separately. Decision logging is off by default.
- Only send necessary source material to the provider. Repair requests can include the original prompt and source. The engine omits the previous candidate for custom patterns, extended PII policies or Unicode escapes. External provider retention is outside the engine's control.
- Authenticate clients, enforce request limits and terminate TLS at the service boundary. The example API does not provide tenant isolation. Avoid sharing source caches between tenants. Disable cross-request model batching where separate execution is required.

## Migration notes

The existing methods remain available. The default policy adds an empty `custom_patterns` list. No new runtime dependency is needed for the default checks. A nonempty list requires PII and the optional extra.

`decision.reason_codes` is a Python property. The HTTP response already has a reason code list. A post-redaction schema failure now returns `redaction_invalid` instead of `all_passed`. Schema error details use declared top-level fields and generic messages to avoid exposing rejected values or dictionary keys. Consumers should use codes instead of parsing text.

Decision logs preserve UUID-shaped request IDs and `req-` followed by one to eight digits. Other labels are replaced with a random ID shared by attempts in one run. Use random UUIDs for correlation. Never use customer data as a request ID.
