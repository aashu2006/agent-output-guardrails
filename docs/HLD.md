# How it works

Use `validate()` to check a response you already have. Use `run()` to ask a model for an answer and retry when needed.

## One response at a time

1. **Check the format.** With a schema, parse JSON and validate it with Pydantic. For plain text, reject blank answers.
2. **Run enabled checks in parallel.** Each reads the same answer. The PII scanner proposes a redacted copy. Groundedness compares claims with the source. Toxicity scores the language.
3. **Choose one action.** The policy weighs all results together. If redaction breaks the schema, the engine blocks the answer.
4. **Check each retry from scratch.** The default budget allows two retries across all checks.

If JSON fails validation, the engine still screens the raw text for PII and toxicity when enabled. A toxic answer gets blocked even if the format could be fixed.

## What reaches the user?

| Action | What the app does |
|---|---|
| `allow` | Show the validated output. |
| `modify` | Show the redacted output. |
| `reask` | Let the provider try again. |
| `block` | Show your own fallback. |

Checker errors and toxicity take priority over retries. Schema and source failures take priority over redaction. A required but missing source blocks immediately.

## Diagrams

<details>
<summary>Response flow and components</summary>

<img width="450" alt="Response validation flow" src="https://github.com/user-attachments/assets/ab90c32f-91fe-445d-b073-d70426f17024" />

<img width="450" alt="Engine components" src="https://github.com/user-attachments/assets/34e7ac0e-5157-4783-a6cf-5e14a0cad531" />

</details>

[Technical reference](LLD.md) · [Benchmarks and limits](RESULTS.md)
