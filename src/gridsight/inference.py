"""Process-wide serialization of ML model loading and inference, bounded by query deadlines.

API requests run in worker threads. Lazily loading torch models from several threads at once
can load the same weights twice (gigabytes of RAM) or crash in native code, and concurrent CPU
inference is not faster than sequential inference. Every model load and forward pass therefore
goes through one re-entrant lock.

Waiting for that lock must never outlive the caller's deadline: otherwise, under load, queued
requests pile up in the worker pool until the whole API (even /health) stops responding. The
workflow publishes its deadline in a context variable; `model_slot()` waits at most until then
and raises `ModelBusyError` instead. Callers without a deadline (ingestion, CLI) wait normally.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

MODEL_LOCK = threading.RLock()

# Monotonic deadline (time.monotonic()) of the request running in this context, if any.
QUERY_DEADLINE: ContextVar[float | None] = ContextVar("gridsight_query_deadline", default=None)

# Set when the caller of the request running in this context asked to stop it (Stop button, or
# the client went away). The workflow checks it between steps and while the model writes.
QUERY_CANCEL: ContextVar[threading.Event | None] = ContextVar(
    "gridsight_query_cancel", default=None
)


class QueryCancelledError(Exception):
    """The caller stopped this request; the workflow ends early and records it as cancelled."""


def raise_if_cancelled() -> None:
    """Raise `QueryCancelledError` if the request running in this context was stopped."""
    cancel = QUERY_CANCEL.get()
    if cancel is not None and cancel.is_set():
        raise QueryCancelledError("Query stopped by the user")


class ModelBusyError(TimeoutError):
    """The models stayed busy until the request's deadline; the caller should answer 503."""


@contextmanager
def model_slot() -> Iterator[None]:
    """Hold the model lock, waiting no longer than the current request's deadline."""
    deadline = QUERY_DEADLINE.get()
    if deadline is None and QUERY_CANCEL.get() is None:
        acquired = MODEL_LOCK.acquire()
    else:
        # Wait in short slices: a stopped request gives up its place instead of waiting on.
        acquired = False
        while not acquired:
            raise_if_cancelled()
            left = None if deadline is None else deadline - time.monotonic()
            if left is not None and left <= 0:
                break
            acquired = MODEL_LOCK.acquire(timeout=0.25 if left is None else min(0.25, left))
    if not acquired:
        raise ModelBusyError("Models busy until the request deadline")
    try:
        yield
    finally:
        MODEL_LOCK.release()
