# Local API

```bash
python -m pip install "agent-output-guardrails[api]"
python -m uvicorn agent_output_guardrails.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

Open [the docs](http://127.0.0.1:8000/docs). Expand **POST /v1/validate**, choose **Try it out**, then **Execute**.

## Check a reply

Send the model output as a string. Add a schema for structured replies.

```json
{
  "candidate": "{\"message\":\"Email alex@example.com\"}",
  "schema": {"message":"str"}
}
```

The API returns `modify` and a JSON string in `output` with the email replaced by `[REDACTED_EMAIL]`. Parse that string to get the cleaned fields.

| HTTP | Result | What to do |
|---|---|---|
| 200 | `allow` or `modify` | Use `output`. |
| 200 | `block` | Show a fallback. Output is null. |
| 422 | Invalid request or schema | Fix the request and retry. |

On other errors, show a fallback. Never fall back to the original model response.

- `candidate` accepts up to 8,000 characters. `source` accepts up to 6,000.
- `schema` accepts a [field map or supported JSON Schema](LLD.md#json-and-schemas). It applies only to this request.
- `checks` reports coverage. `reason_codes` explains the action. `timings_ms` measures engine time.
- The API validates one answer. It never calls a model provider for retries.

Text and JSON share one engine per server process. Model checks share two workers. Add `--api` to the [latency commands](README.md#run-the-checks) to include schema building and FastAPI handling in process. Network time is excluded.

## Enable source checks

Install `agent-output-guardrails[api,ml]` and make a local copy of [default.yaml](../config/default.yaml). Change its enabled checks to `[schema, pii, groundedness]` and restart the server.

```bash
GUARDRAILS_CONFIG=/path/to/policy.yaml python -m uvicorn agent_output_guardrails.api:app --host 127.0.0.1 --no-access-log
```

Try this request with the models available locally.

```json
{"candidate":"90 days.","source":"Refunds take 7 days."}
```

Expect `block`. With groundedness disabled, supplying a source returns 422. Check [GET /health](http://127.0.0.1:8000/health) for configured checks. Models load on first use by default.

## Warm up models

Set `GUARDRAILS_WARMUP=1` on the server command to run a synthetic check before accepting requests. Startup takes longer, and the server stops if a configured model fails to load or run. With cached models, add `HF_HUB_OFFLINE=1` to stay offline.

To measure startup and first request time with all checks enabled, run

```bash
GUARDRAILS_WARMUP=1 HF_HUB_OFFLINE=1 python -m benchmarks.latency_bench --api --require-all --requests 100 --target-p95 50
```

The API has no authentication or rate limiting. Keep it on localhost. The interactive docs load browser assets from a CDN.
