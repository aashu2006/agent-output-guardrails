"""Transformers lazy imports and first-time model construction share process state."""
from threading import Lock

MODEL_LOAD_LOCK = Lock()
