"""Local Chitragupta PERSON head. No downloads, remote code or other PII labels."""
from collections import deque
from concurrent.futures import Future
from contextlib import nullcontext
from pathlib import Path
from threading import Lock

from agent_output_guardrails.checks._model_loading import MODEL_LOAD_LOCK


def _spans(text, offsets, tags):
    spans = []
    active = False
    for (start, end), tag in zip(offsets, tags, strict=True):
        if start == end:
            continue
        if not 0 <= start < end <= len(text):
            raise ValueError("Invalid tokenizer offset")
        if tag == "I-PERSON" and active:
            spans[-1] = (spans[-1][0], end)
        elif tag in {"B-PERSON", "I-PERSON"}:
            spans.append((start, end))
        active = tag in {"B-PERSON", "I-PERSON"}
    # SentencePiece may assign two subwords the same original character,
    # including a leading space marker and the first letter of an Indic name.
    merged = []
    for start, end in spans:
        raw = text[start:end]
        if not raw.strip():
            continue
        left = start + len(raw) - len(raw.lstrip())
        right = start + len(raw.rstrip())
        if merged and left < merged[-1][1]:
            a, b = merged[-1]
            merged[-1] = min(a, left), max(b, right)
        else:
            merged.append((left, right))
    return merged


def load_indic_detector(
    directory: str | Path, *, device: str = "cpu", fp16: bool = False, batch_requests: bool = False,
    organization_context: bool = False,
):
    """Load a trusted local model once. Oversized inputs fail closed without truncation."""
    if device not in ("cpu", "mps"):
        raise ValueError("Expected cpu or mps for name inference")
    if type(fp16) is not bool or (fp16 and device != "mps"):
        raise ValueError("fp16 requires MPS and an explicit boolean")
    if type(batch_requests) is not bool or (batch_requests and device != "mps"):
        raise ValueError("Request batching requires MPS and an explicit boolean")
    if type(organization_context) is not bool:
        raise ValueError("organization_context must be a boolean")
    folder = Path(directory)
    if not folder.is_dir():
        raise ValueError("A local Chitragupta model directory is required")
    with MODEL_LOAD_LOCK:
        import torch
        from transformers import XLMRobertaForTokenClassification, XLMRobertaTokenizerFast

        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("Apple MPS is unavailable")
        tokenizer = XLMRobertaTokenizerFast.from_pretrained(folder, local_files_only=True)
        model, info = XLMRobertaForTokenClassification.from_pretrained(
            folder, local_files_only=True, use_safetensors=True, output_loading_info=True
        )
        model.eval().to(device)
        if fp16:
            model.half()
    labels = model.config.id2label
    if info["missing_keys"] or info["mismatched_keys"] or not {"B-PERSON", "I-PERSON"} <= set(labels.values()):
        raise ValueError("Missing weights or person labels")

    # Bound outstanding GPU work per model, including oversized batches.
    gate = Lock() if device == "mps" else nullcontext()

    @torch.inference_mode()
    def predict(texts):
        inputs = tokenizer(texts, padding=True, return_offsets_mapping=True, return_tensors="pt", verbose=False)
        offsets = inputs.pop("offset_mapping").tolist()
        if any(len(row) > 512 for row in offsets):
            raise ValueError("Name detector token limit exceeded")
        with gate:
            logits = model(**inputs.to(device)).logits.cpu()
        if not torch.isfinite(logits).all():
            raise ValueError("Invalid name predictions")
        predictions = [
            _spans(text, row, (labels[idx] for idx in ids))
            for text, row, ids in zip(texts, offsets, logits.argmax(-1).tolist(), strict=True)
        ]

        if organization_context:
            from agent_output_guardrails.checks.organization_context import filter_organizations
            return [filter_organizations(t, spans) for t, spans in zip(texts, predictions, strict=True)]
        return predictions

    return IndicDetector(_ShortBatch(predict) if batch_requests else predict)


class IndicDetector:
    """Batch independent JSON fields within one request. Never retain a reply."""

    def __init__(self, predict):
        self._predict = predict

    def __call__(self, text):
        return self._predict([text])[0] if text.strip() else []

    def for_fields(self, fields):
        results = dict.fromkeys(fields)
        texts = [text for text in results if text.strip()]
        for start in range(0, len(texts), 8):
            batch = texts[start:start + 8]
            results.update(zip(batch, self._predict(batch), strict=True))

        def lookup(text):
            return results[text] if text.strip() else []

        return lookup


class _ShortBatch:
    """Combine queued short fields on a busy device without delaying an idle call."""

    def __init__(self, predict):
        self._predict = predict
        self._pending = deque()
        self._lock = Lock()
        self._device = Lock()

    def __call__(self, texts):
        # Long sequences need their own padding budget.
        if any(len(text) > 160 for text in texts):
            return self._predict(texts)
        result = Future()
        with self._lock:
            self._pending.append((texts, result))
        while not result.done():
            with self._device:
                if result.done():
                    break
                with self._lock:
                    group = [self._pending.popleft() for _ in range(min(4, len(self._pending)))]
                try:
                    fields = [text for batch, _ in group for text in batch]
                    spans = self._predict(fields)
                    if len(spans) != len(fields):
                        raise ValueError("Incomplete name batch")
                except Exception:
                    for _, future in group:
                        future.set_exception(RuntimeError("Name batch failed"))
                else:
                    start = 0
                    for batch, future in group:
                        future.set_result(spans[start:start + len(batch)])
                        start += len(batch)
        return result.result()
