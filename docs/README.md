# Docs

[Python quickstart](../README.md) · [Local API](API.md) · [How it works](HLD.md) · [Technical reference](LLD.md)

Reuse one engine across requests. Show `decision.output` for `allow` and `modify`. If it’s `None`, show a fallback. See the [structured reply example](../examples/quickstart.py) and [default checks](../config/default.yaml).

In the [playground](https://agent-output-guardrails.streamlit.app), open **Use in your app** after a check to copy a Python, API or cURL example.

## Enable ML

```bash
python -m pip install "agent-output-guardrails[ml]"
```

Enable `toxicity` or `groundedness` in `PolicyConfig`. Models download on first use. Groundedness blocks replies without a source by default. The playground skips that check when the source is missing.

## Run the checks

From the repo root, install the local code and run the tests.

```bash
python -m pip install -e ".[dev,api]"
python examples/quickstart.py
python -m pytest -q
python -m benchmarks.latency_bench --core-only --requests 100 --target-p95 5

# With the ml extra and cached models
HF_HUB_OFFLINE=1 python -m pytest -q --run-slow
HF_HUB_OFFLINE=1 python -m benchmarks.latency_bench --require-all --requests 100 --target-p95 50
```

[Results](RESULTS.md) · [Release guide](RELEASE.md) · [Changelog](../CHANGELOG.md) · [Apache 2.0](../LICENSE)
