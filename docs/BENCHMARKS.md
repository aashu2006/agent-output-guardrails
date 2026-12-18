# Local reliability checks

Measure validation, API overhead and the playground separately. All inputs here are synthetic. Use an idle machine, record system load and run one benchmark at a time. Keep failed runs in the report.

## Latency

These are engineering goals for short warmed requests. They aren't service guarantees.

| Workload | p95 goal |
|---|---:|
| Schema and default PII | 5 ms |
| Local contact detection with names | 30 ms |
| SDK with schema, default PII, toxicity and groundedness | 100 ms (50 ms stretch) |
| Same checks through in-process FastAPI | 150 ms |
| Playground click to visible verdict | 1 s |

Use the [test setup](README.md#run-the-checks) with cached weights. Run these from the checkout.

```bash
export HF_HUB_OFFLINE=1
python -m benchmarks.latency_bench --core-only --requests 100 --target-p95 5
python -m benchmarks.latency_bench --require-all --requests 100 --target-p95 100
python -m benchmarks.latency_bench --api --require-all --requests 100 --target-p95 150
python -m benchmarks.model_profile
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m benchmarks.repeated_claims
```

The repeated-claim test compares two passes with reuse enabled and two with reuse disabled. Each times 30 warmed requests containing 2, 8 or 16 copies of a claim. It stops on a different action, output or check summary.

For a dedicated CPU process, try setting `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` before starting Python. This limits contention between the parallel model checks on our short workload. The settings also affect other libraries in that process. Compare against your normal configuration, especially for large batches. To limit only PyTorch in a benchmark, add `--torch-threads 1`. The SDK leaves the host's thread settings alone.

The API uses FastAPI's test client. It includes JSON and request handling. Network, TLS, provider time and cold model loading are outside the warm measurement. The profiler times model calls inside the reference workload. Toxicity and groundedness overlap. Entailment only runs for eligible claims, so call counts differ. Adding their percentiles would overstate wall time.

## Optional CPU experiment

In the separate comparison environment below, install `onnx==1.23.2` and `onnxruntime==1.32.0`. Cache `unitary/toxic-bert` locally first. Run `HF_HUB_OFFLINE=1 python -m benchmarks.toxicity_runtime`. It exports temporary FP32 and dynamic INT8 graphs, rotates the three runtimes on identical pretokenized examples, and checks for score drift and threshold crossings. A single CPU thread runs 100 examples per runtime. The test excludes tokenization, policy and other models. It measures agreement with the original model. It cannot establish correctness.

## Browser

Run Streamlit locally with the optional ML and name models and no provider key. In another terminal with Playwright and local Chrome installed, run the second command.

```bash
HF_HUB_OFFLINE=1 python -m streamlit run deploy/streamlit/app.py --server.address 127.0.0.1 --server.port 8537 --server.headless true
python -m benchmarks.playground_latency --port 8537 --requests 100
```

The test uses the free-text form with a source and checks that all three applicable checks ran. It alternates supported and contradicted answers to avoid counting a stale result. The timer starts at the browser click and ends at the animation frame following the visible verdict. Two warmups and page startup are excluded. A hosted user also experiences network delay and shared cloud resources. Ask a model has separate provider costs.

## Full FP32 comparison

Use the isolated Python 3.12 comparison environment below with PyTorch 2.15, Transformers 4.51.3 and the ONNX packages above. Cache all three default models first. Allow about 800 MiB of temporary disk space plus memory for both runtimes.

```bash
HF_HUB_OFFLINE=1 python -m benchmarks.onnx_pipeline --threads 1 --requests 100
HF_HUB_OFFLINE=1 python -m benchmarks.onnx_pipeline --threads 1 --workers 4 --requests 384
```

The harness temporarily replaces only model forward calls inside the benchmark process. Tokenization, pooling, thresholds and policy stay the same. It compares actions, returned text, reason codes and check summaries except floating-point scores. A model error or mismatch stops timing. With multiple callers, both runtimes must also match the serial PyTorch reference. It cycles through PyTorch, ONNX twice and PyTorch again. Do not compare its memory use with a single-runtime deployment.

## Contact comparison

Use a separate Python 3.12 environment. The comparison packages are optional and stay out of the SDK. Prepare these assets once before running offline.

```bash
python -m pip install -e ".[ner]" presidio-analyzer==2.2.358 presidio-anonymizer==2.2.358 \
  guardrails-ai==0.11.0 guardrails-ai-detect-pii==0.0.6 llm-guard==0.3.16 \
  transformers==4.51.3 spacy==3.8.21 anyascii==0.3.3
python -m spacy download en_core_web_sm
python -m spacy download xx_ent_wiki_sm
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Isotonic/deberta-v3-base_finetuned_ai4privacy_v2", revision="9ea992753ab2686be4a8f64605ccc7be197ad794", allow_patterns=["*.json", "spm.model", "model.safetensors"])'
```

For the measured runs both spaCy models were 3.8.0. Each invocation starts a fresh process. Repeat in different orders to spot load variation.

```bash
export HF_HUB_OFFLINE=1
for tool in sdk presidio guardrails llm-guard; do
  python -m benchmarks.contact_bench "$tool"
done
python -m benchmarks.contact_bench sdk --names-only
python -m benchmarks.contact_bench multilingual --names-only
python -m benchmarks.contact_bench sdk --followup
python -m benchmarks.contact_bench sdk --holdout
python -m benchmarks.contact_bench sdk --audit
python -m benchmarks.name_generalization
python -m benchmarks.contact_bench multilingual --followup
```

All four [adapters](../benchmarks/contact_bench.py) redact person names, phones and email on the same [84 replies](../benchmarks/contact_cases.py). Each uses English configuration. The SDK uses local transliteration too. Presidio uses the small spaCy model. Guardrails AI's [DetectPII](https://github.com/guardrails-ai/detect_pii) wraps Presidio, so the benchmark supplies the same analyzer during construction. This is separate from its Advanced PII product. LLM Guard's [Anonymize](https://github.com/protectai/llm-guard/blob/main/llm_guard/input_scanners/anonymize.py) is an input scanner used here on reply text. It uses its own DeBERTa model and a vault cleared after each reply. Setup limits its language list to English to avoid unrelated downloads.

Each positive has one target. A correct mask removes the entire target and preserves all other text. Adjacent masks count as one removal. This measures redaction, regardless of the exact category assigned. Partial masks count as a miss and a false positive. A changed clean reply counts as one false positive. Three warmups precede timing. Peak process RSS includes imports and model initialization. The follow-up set has 28 names and 20 controls. The later holdout has 24 names and 16 controls. Both have since informed fixes, so use them as regression tests. The audit adds 24 names and 16 controls. All three sets informed the current detector. The generalization sample tests 32 further names and 24 controls. It deliberately excludes Latin first names in the hint list.

See [measured results](RESULTS.md#phase-2-reliability). Repeat on your domain before choosing a model.

## India name challenge

Use separate processes in the Python 3.12 comparison environment above. The [frozen sample](../benchmarks/india_cases.py) has 160 positive replies and 80 controls. The detector sees plain text without annotation brackets. We count exact Unicode character offsets. A partial mask adds both a false positive and a miss. All inputs are synthetic. The sample covers single and full names, Hinglish, several Indian scripts, ambiguous names, companies and cities.

The candidate is the raw PERSON head of [Chitragupta](https://huggingface.co/LatentAILabs/chitragupta-pii-indic/tree/ad42bdadf9f4ec9884c4bdbf3c1b710ee52aa795). Download only the weights and tokenizer files once. Keep the model outside the checkout.

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("LatentAILabs/chitragupta-pii-indic", revision="ad42bdadf9f4ec9884c4bdbf3c1b710ee52aa795", allow_patterns=["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"], local_dir="../indic-ner")'
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.india_ner
python -m benchmarks.india_ner --indic ../indic-ner
```

The scanner times exclude loading and three warmups. Peak RSS includes the interpreter, imports and model. The candidate uses one PyTorch CPU thread. The harness never runs third-party model code or contacts an inference API.

## Standalone ONNX

This experimental backend runs FP32 on CPU. It uses the three default checkpoints and requires a trusted local bundle. Never load untrusted model files. The manifest detects accidental changes to the bundle. It cannot establish authorship.

Export from the Python 3.12 environment in the [FP32 comparison](#full-fp32-comparison), with the three checkpoints already cached. The output directory must be new. Run the parity check in that same environment.

```bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.onnx_pipeline --export-only ../guard-fp32
python -m benchmarks.onnx_load ../guard-fp32 --verify --schedules default pool batch --requests 12
```

For independent timings use a fresh process for each run, without `--verify`. The inference environment only needs the SDK's `onnx` extra, plus `api` and `dev` for the in-process HTTP benchmark.

```bash
python -m pip install -e ".[onnx,api,dev]"
python -m benchmarks.onnx_load ../guard-fp32 --schedules pool --workers 4 --requests 384
python -m benchmarks.onnx_load ../guard-fp32 --schedules pool --workers 4 --requests 384 --api
```

To measure the combined SDK path, install the ML dependencies in the same environment and use the local model from the [India name challenge](#india-name-challenge). The reported startup time excludes the name model load.

```bash
python -m benchmarks.onnx_load ../guard-fp32 --schedules pool --workers 4 --requests 384 --indic ../indic-ner
```

The default schedule uses two check workers. The pool experiment uses four. The batch experiment also waits one millisecond to combine toxicity windows from simultaneous requests. Only the benchmark combines toxicity windows across requests. A caller and a check worker are different. Each caller can submit toxicity and groundedness work in parallel.

For a local service, supply the engine factory explicitly. This backend rejects source caching and uses one intra-op thread per session by default. Loading a missing or incompatible bundle stops startup. Invalid model output blocks the request.

```python
from functools import partial
from agent_output_guardrails.api import create_app
from agent_output_guardrails.config import PolicyConfig
from agent_output_guardrails.onnx_cpu import create_onnx_engine

config = PolicyConfig(enabled=["schema", "pii", "toxicity", "groundedness"])
factory = partial(create_onnx_engine, "../guard-fp32", check_workers=4)
app = create_app(config, engine_factory=factory)
```

## Apple GPU for names

Use the [local name weights](#india-name-challenge) and [ONNX bundle](#standalone-onnx) together. Install the ML, ONNX, API and test dependencies in the same environment. Use a Mac with PyTorch MPS support. Only the name model runs on the GPU. The remaining models run on CPU.

```bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.indic_parity ../guard-fp32 ../indic-ner
for trial in 1 2 3; do
  python -m benchmarks.onnx_load ../guard-fp32 --indic ../indic-ner --indic-device mps --schedules pool --workers 4 --requests 384
  python -m benchmarks.onnx_load ../guard-fp32 --indic ../indic-ner --indic-device mps --schedules pool --workers 4 --requests 384 --api
done
```

For the optional half-precision name model, append `--indic-fp16` to both the parity command and each timing command. The reference always runs in FP32 on CPU. The ONNX models stay in FP32 throughout.

The parity check compares individual name offsets and structured decisions on all 240 challenge replies, first on CPU with one caller and then on MPS with four. It fails on missing checks, errors or differences in offsets, actions, outputs, reason codes or PII summaries. The timing runs use the six short JSON payloads, separate from the accuracy sample. The model loads before timing. Each detector permits one GPU call at a time. To reproduce the optimized runs, add both `--indic-fp16` and `--batch-names` to the parity and timing commands. The latter combines up to four waiting name batches without a timer. Groups with a field longer than 160 characters run separately.

## CPU name experiments

Use the [India model files](#india-name-challenge) and the Python 3.12 export environment above. The FP32 graph and its word table belong together. Generate them locally from the same checkpoint and only load trusted files. The INT8 graph is for comparisons only. The export needs a new directory and several GB of RAM and disk.

```bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmarks.indic_cpu ../indic-ner ../name-cpu --export --verify --bundle ../guard-fp32
python -m benchmarks.indic_parity ../guard-fp32 ../indic-ner --name-graph ../name-cpu --name-threads 6 --batch-names
python -m benchmarks.onnx_load ../guard-fp32 --indic ../indic-ner --name-graph ../name-cpu --name-threads 6 --batch-names --schedules pool --workers 4 --requests 384
```

Add `--api` to the last command for in-process FastAPI. The name session uses six threads here. The other sessions use one each. Tune on the actual machine. The harness precomputes model predictions for the benchmark's fixed schema labels. It never caches user values.

## Platform probe

Run `HF_HUB_OFFLINE=1 python -m benchmarks.platform_probe` with the `ner` extra and English model for the standard detector. Pass the local India model folder to compare in a separate process. Both runs include the [support and payment samples](../benchmarks/entity_cases.py). The raw column is the detector output. The contextual column simulates the organization filter on those spans. The playground uses the standard detector without that filter. Timings include the filter.

After downloading the pinned files, run `python -m benchmarks.platform_probe ../indic-ner` with the ML dependencies, Transformers 4.51.3 and psutil. This measures single-caller FP32 CPU names, peak process memory and exact spans. It reports raw and context-filtered counts for three synthetic sets. Company errors count affected replies. Precision counts each false span separately. The [platform workflow](../.github/workflows/platforms.yml) runs this probe and core checks on Linux, macOS and Windows for relevant PRs into dev.
