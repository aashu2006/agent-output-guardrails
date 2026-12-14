# Local API

[Start the server](../README.md#use-http) and open [the docs](http://127.0.0.1:8000/docs). Expand **POST /v1/validate**, choose **Try it out**, then **Execute**.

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
- `schema` accepts a [field map or supported JSON Schema](LLD.md#json-and-schemas).
- `checks` reports coverage. `reason_codes` explains the action. `timings_ms` measures engine time.
- The API validates one answer. It never calls a model provider for retries.

## Enable source checks

Install `.[api,ml]` and make a local copy of [default.yaml](../config/default.yaml). Change its enabled checks to `[schema, pii, groundedness]` and restart the server.

```bash
GUARDRAILS_CONFIG=/path/to/policy.yaml python -m uvicorn guardrails.api:app --host 127.0.0.1 --no-access-log
```

Try this request with the models available locally.

```json
{"candidate":"90 days.","source":"Refunds take 7 days."}
```

Expect `block`. With groundedness disabled, supplying a source returns 422. Check [GET /health](http://127.0.0.1:8000/health) for configured checks. Models load on first use, so health alone doesn't confirm they're ready.

The API has no authentication or rate limiting. Keep it on localhost. The interactive docs load browser assets from a CDN.
