"""Opt-in FP32 CPU inference for trusted, locally exported default checkpoints."""
import hashlib
import json
from pathlib import Path

from agent_output_guardrails.checks.groundedness import (
    DEFAULT_EMBEDDING_MODEL, DEFAULT_NLI_MODEL, EMBED_BATCH_SIZE, EMBED_MAX_TOKENS,
    GroundednessChecker, _unique_inputs,
)
from agent_output_guardrails.checks.toxicity import ToxicityScanner, _token_chunks
from agent_output_guardrails.config import PolicyConfig
from agent_output_guardrails.engine import GuardrailEngine

MODELS = {"embedding": DEFAULT_EMBEDDING_MODEL, "nli": DEFAULT_NLI_MODEL, "toxicity": "unitary/toxic-bert"}
LABELS = {
    "nli": ["contradiction", "entailment", "neutral"],
    "toxicity": ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"],
}


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


class _Session:
    def __init__(self, folder, key, manifest, threads):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        graph = folder / f"{key}.onnx"
        tokenizer = folder / f"{key}.json"
        for path in (graph, tokenizer):
            if manifest["sha256"].get(path.name) != digest(path):
                raise ValueError(f"Invalid ONNX bundle file: {path.name}")
        self.key = key
        self.encoder = Tokenizer.from_file(str(tokenizer))
        self.encoder.enable_truncation(max_length=EMBED_MAX_TOKENS if key == "embedding" else 512)
        self.encoder.enable_padding(pad_id=0, pad_token="[PAD]")
        if key == "toxicity":
            # Window offsets must come from the *untruncated* encoding.
            self.window_encoder = Tokenizer.from_file(str(tokenizer))
            self.window_encoder.no_truncation()
            self.window_encoder.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(graph), options, providers=["CPUExecutionProvider"])
        self.inputs = {item.name for item in self.session.get_inputs()}

    def tokenizer(self, text, *, add_special_tokens, return_offsets_mapping):
        return {"offset_mapping": self.window_encoder.encode(text, add_special_tokens=add_special_tokens).offsets}

    def batch(self, texts):
        import numpy as np

        rows = self.encoder.encode_batch(texts)
        fields = {"input_ids": "ids", "attention_mask": "attention_mask", "token_type_ids": "type_ids"}
        arrays = {k: np.asarray([getattr(r, fields[k]) for r in rows], dtype=np.int64) for k in self.inputs}
        logits = self.session.run(["output"], arrays)[0]
        shape = ((*arrays["input_ids"].shape, 384) if self.key == "embedding"
                 else (len(rows), len(LABELS[self.key])))
        if logits.shape != shape or not np.isfinite(logits).all():
            raise ValueError("Unexpected ONNX output")
        return logits, arrays["attention_mask"]

    def __call__(self, inputs):
        import numpy as np

        scores = []
        for i in range(0, len(inputs), 16):
            logits, _ = self.batch(inputs[i:i + 16])
            if self.key == "toxicity":
                # All six labels in this checkpoint are independent toxic classes.
                probs = 1 / (1 + np.exp(-np.clip(logits.max(axis=1), -80, 80)))
            else:
                weights = np.exp(logits - logits.max(axis=1, keepdims=True))
                probs = weights[:, 1] / weights.sum(axis=1)
            scores.extend(probs.tolist())
        return scores

    def vectors(self, texts):
        import numpy as np

        unique, restore = _unique_inputs(texts)
        result = []
        for i in range(0, len(unique), EMBED_BATCH_SIZE):
            hidden, attention = self.batch(unique[i:i + EMBED_BATCH_SIZE])
            mask = attention[..., None].astype(np.float32)
            pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            if not np.isfinite(norms).all() or (norms == 0).any():
                raise ValueError("Invalid embedding norm")
            result.append(pooled / norms)
        vectors = np.concatenate(result)
        return vectors if restore is None else vectors[restore]

    def embed(self, claims, chunks):
        if len(chunks) + len(claims) <= EMBED_BATCH_SIZE and all(len(t) <= 400 for t in chunks + claims):
            vectors = self.vectors(chunks + claims)
            return (vectors[len(chunks):] @ vectors[:len(chunks)].T).tolist()
        return (self.vectors(claims) @ self.vectors(chunks).T).tolist()


class _StrictToxicity(ToxicityScanner):
    def _chunk(self, text, classifier):
        # A broken offset encoder must block, even if a word fallback would succeed.
        return _token_chunks(text, classifier.tokenizer)


def create_onnx_engine(
    directory, *, config: PolicyConfig, schema=None, threads: int = 1, check_workers: int = 2,
    name_detector=None,
):
    """Build an offline engine. Only use a bundle you exported and trust."""
    if type(threads) is not int or threads < 1:
        raise ValueError("threads must be positive")
    if config.cache_source_embeddings:
        raise ValueError("ONNX source caching is unsupported")
    folder = Path(directory)
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest.get("models") != MODELS or manifest.get("labels") != LABELS:
        raise ValueError("Unexpected ONNX model or label mapping")
    toxicity = ground = None
    if "toxicity" in config.enabled:
        toxicity = _StrictToxicity(threshold=config.toxicity_threshold,
                                   classifier=_Session(folder, "toxicity", manifest, threads))
    if "groundedness" in config.enabled:
        ground = GroundednessChecker(
            t_low=config.groundedness_t_low, t_ground=config.groundedness_threshold,
            on_missing_source=config.groundedness_on_missing_source,
            embedder=_Session(folder, "embedding", manifest, threads).embed,
            nli_classifier=_Session(folder, "nli", manifest, threads),
        )
    return GuardrailEngine(schema=schema, config=config, toxicity_scanner=toxicity,
                           groundedness_checker=ground, check_workers=check_workers,
                           name_detector=name_detector)
