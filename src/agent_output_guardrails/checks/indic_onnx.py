"""Experimental local FP32 execution for trusted Chitragupta exports."""
from pathlib import Path

from agent_output_guardrails.checks.indic_ner import IndicDetector, _ShortBatch


def _static_fields(detector, schema):
    # Only precompute public, static schema labels. Never store submitted values.
    known = {key: tuple(detector(key)) for key in schema.model_fields}

    def predict(texts):
        unseen = [text for text in texts if text not in known]
        results = detector._predict(unseen) if unseen else []
        if len(results) != len(unseen):
            raise ValueError("Incomplete name predictions")
        remaining = iter(results)
        return [list(known[text]) if text in known else next(remaining) for text in texts]

    return predict


def load_onnx_names(source, folder, *, threads=1, schema=None, batch_requests=False,
                    organization_context=False):
    """Load trusted local weights. Pass a fixed Pydantic class for static field reuse."""
    if type(threads) is not int or threads < 1 or type(batch_requests) is not bool:
        raise ValueError("Invalid CPU execution settings")
    if type(organization_context) is not bool:
        raise ValueError("organization_context must be a boolean")
    detector = _load(Path(source), Path(folder), "head", threads)
    predict = detector._predict if schema is None else _static_fields(detector, schema)
    if batch_requests:
        predict = _ShortBatch(predict)
    if not organization_context:
        return IndicDetector(predict)

    from agent_output_guardrails.checks.organization_context import filter_organizations

    def contextual(texts):
        return [filter_organizations(text, spans)
                for text, spans in zip(texts, predict(texts), strict=True)]

    return IndicDetector(contextual)


def _load(source, folder, mode, threads):
    import numpy as np
    import onnxruntime as ort
    from transformers import XLMRobertaTokenizerFast, AutoConfig
    from agent_output_guardrails.checks.indic_ner import IndicDetector, _spans

    tokenizer = XLMRobertaTokenizerFast.from_pretrained(source, local_files_only=True)
    config = AutoConfig.from_pretrained(source, local_files_only=True)
    labels = config.id2label
    if not {"B-PERSON", "I-PERSON"} <= set(labels.values()):
        raise ValueError("Missing PERSON labels")
    table = np.load(folder / "words.npy", mmap_mode="r", allow_pickle=False)
    if table.shape != (config.vocab_size, config.hidden_size) or table.dtype != np.float32:
        raise ValueError("Invalid word embeddings")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(folder / f"{mode}.onnx"), options, providers=["CPUExecutionProvider"])

    def predict(texts):
        encoded = tokenizer(texts, padding=True, return_offsets_mapping=True, return_tensors="np")
        ids = encoded["input_ids"]
        if ids.shape[1] > 512:
            raise ValueError("Name input too long")
        mask = encoded["attention_mask"].astype(np.int64)
        valid = (ids != tokenizer.pad_token_id).astype(np.int64)
        positions = valid.cumsum(axis=1) * valid + tokenizer.pad_token_id
        logits, = session.run(None, {"words": table[ids], "mask": mask, "positions": positions})
        if logits.shape != (*ids.shape, len(labels)) or not np.isfinite(logits).all():
            raise ValueError("Invalid logits")
        return [_spans(text, offsets, (labels[int(i)] for i in tags))
                for text, offsets, tags in zip(texts, encoded["offset_mapping"].tolist(),
                                                 logits.argmax(-1), strict=True)]

    return IndicDetector(predict)
