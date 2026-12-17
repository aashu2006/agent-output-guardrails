"""Ordered, bounded calls into the synchronous validation contract."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from threading import Event, Lock
from typing import TYPE_CHECKING, Sequence

from pydantic import BaseModel

from agent_output_guardrails.policy import Decision

if TYPE_CHECKING:
    from agent_output_guardrails.engine import GuardrailEngine


_cancelled: ContextVar[Event | None] = ContextVar("validation_cancelled", default=None)


def check_cancelled():
    stop = _cancelled.get()
    if stop is not None and stop.is_set():
        raise asyncio.CancelledError


async def offload(func, /, *args, **kwargs):
    """A running thread cannot be interrupted. Stop before new requests or retries."""
    stop = Event()
    token = _cancelled.set(stop)
    try:
        return await asyncio.to_thread(func, *args, **kwargs)
    except asyncio.CancelledError:
        stop.set()
        raise
    finally:
        _cancelled.reset(token)


@dataclass(frozen=True, repr=False)
class ValidationItem:
    """One batch input. Omit potentially sensitive contents from repr."""

    candidate: str
    source: str | None = None
    schema: type[BaseModel] | None = None
    request_id: str | None = None


def validate_items(
    engine: "GuardrailEngine", items: Sequence[str | ValidationItem], concurrency: int,
) -> list[Decision]:
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
        raise TypeError("Expected a sequence of strings or ValidationItem objects")
    rows = [ValidationItem(item) if isinstance(item, str) else item for item in items]
    for row in rows:
        if (not isinstance(row, ValidationItem) or not isinstance(row.candidate, str)
                or (row.source is not None and not isinstance(row.source, str))
                or (row.schema is not None and not (isinstance(row.schema, type) and issubclass(row.schema, BaseModel)))):
            raise TypeError("Invalid validation item")

    def check(row):
        check_cancelled()
        return engine.validate(row.candidate, source=row.source, schema=row.schema, request_id=row.request_id)

    if concurrency == 1 or len(rows) < 2:
        return [check(row) for row in rows]

    # Separate caller workers from the engine's checker pool to avoid nested waits.
    # Only schedule one future per worker, even for a large input list.
    pending = iter(enumerate(rows))
    lock = Lock()
    results: dict[int, Decision] = {}

    def worker():
        while True:
            with lock:
                entry = next(pending, None)
            if entry is None:
                return
            index, row = entry
            decision = check(row)
            with lock:
                results[index] = decision

    size = min(concurrency, len(rows))
    with ThreadPoolExecutor(max_workers=size, thread_name_prefix="validation") as callers:
        futures = [callers.submit(copy_context().run, worker) for _ in range(size)]
        for future in futures:
            future.result()
    return [results[i] for i in range(len(rows))]
