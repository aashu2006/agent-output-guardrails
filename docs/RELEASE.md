# Release notes for maintainers

## Tested setup

The [quickstart](../README.md) installs from [PyPI](https://pypi.org/project/agent-output-guardrails/). Use the [local setup](README.md#run-the-checks) to test changes before release.

Tested on macOS with Python 3.14.7. See [pyproject.toml](../pyproject.toml) for supported dependency ranges.

| Setup | Versions tested |
|---|---|
| Clean install | Pydantic 2.14.4 |
| Local suite | Pydantic 2.13.5, pytest 9.1.1, HTTPX 0.29.0 |
| API | FastAPI 0.168.0, Uvicorn 0.54.0, PyYAML 6.0.3 |
| ML | PyTorch 2.15.0, Transformers 5.23.0 |

## Models and licensing

The ML checks load models by name. These are the cached revisions tested locally. Fresh downloads can differ.

| Check | Model card | Tested revision |
|---|---|---|
| Toxicity | [Toxic BERT](https://huggingface.co/unitary/toxic-bert) | `4d6c22e74ba2fdd26bc4f7238f50766b045a0d94` |
| Source matching | [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| Entailment | [DeBERTa](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall) | `a150876415327c80daeff35ca6f68f5ed8cf5c24` |

All three model cards list Apache 2.0. The project code uses [Apache 2.0](../LICENSE). Check each model card separately before redistributing weights.

The optional name checker uses [spaCy en_core_web_sm](https://huggingface.co/spacy/en_core_web_sm) 3.8.0 (MIT), installed separately. For the name tests, install `.[ner]` and run `python -m spacy download en_core_web_sm`.

## Release checklist

1. Review the changes on `dev`. Match the version in `pyproject.toml` and `CHANGELOG.md`.
2. Run the [core and offline checks](README.md#run-the-checks). Install `.[ml]` for model tests. Record skips, failures and latency in [Results](RESULTS.md).
3. Check that the wheel ships only the `agent_output_guardrails` import package. The distribution name stays `agent-output-guardrails`.
4. Build from a clean checkout with an empty `dist/` directory.

```bash
python -m pip install build twine
python -m build
python -m twine check --strict dist/*
```

5. Install the wheel in a fresh environment. Run `python -m pip check` and the PyPI example outside the checkout.
6. After review, merge into `main`. Repeat the build and checks on the release commit. Tag it and publish the verified files only after approval. Verify a clean install from PyPI before announcing the release.
