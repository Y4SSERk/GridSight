"""Per-process query controls of the API: the per-user rate limit and the stoppable-query registry.

Both live in memory: the API runs a single worker process (see the Dockerfile), and neither
needs to survive a restart (a restart ends every running query anyway).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable
    from uuid import UUID


class QueryRateLimiter:
    """Per-user sliding window on queries.

    Admission control (MAX_CONCURRENT_QUERIES) protects the server; this stops one account
    from taking every slot, minute after minute, away from its colleagues.
    """

    # Above this many tracked users, idle ones are swept so memory stays bounded.
    _SWEEP_ABOVE = 256

    def __init__(self, per_minute: int, window_seconds: float = 60.0) -> None:
        self.per_minute = per_minute
        self.window = window_seconds
        self._hits: dict[UUID, list[float]] = {}
        self._lock = threading.Lock()

    def retry_after(self, user_id: UUID) -> int:
        """Record a query; 0 when allowed, else the seconds to wait (nothing is recorded)."""
        if self.per_minute <= 0:
            return 0
        now = time.monotonic()
        with self._lock:
            if len(self._hits) > self._SWEEP_ABOVE:
                self._sweep(now)
            hits = [t for t in self._hits.get(user_id, []) if now - t < self.window]
            if len(hits) >= self.per_minute:
                self._hits[user_id] = hits
                return max(1, int(self.window - (now - hits[0])) + 1)
            hits.append(now)
            self._hits[user_id] = hits
            return 0

    def tracked_users(self) -> int:
        """How many users currently have an entry (for tests and diagnostics)."""
        with self._lock:
            return len(self._hits)

    def _sweep(self, now: float) -> None:
        """Forget users whose every recorded query has left the window (lock held)."""
        idle = [
            uid for uid, hits in self._hits.items() if not hits or now - hits[-1] >= self.window
        ]
        for uid in idle:
            del self._hits[uid]


@dataclass(frozen=True)
class _RunningQuery:
    owner: UUID
    cancel: threading.Event
    registered_at: float


class RunningQueries:
    """Streamed queries that their client can still stop: query_id -> owner and cancel event.

    An entry is removed when its stream ends. A stream that never starts (the client left
    before the first read) cannot remove its own entry, so an entry is also considered gone
    once its run was stopped or once its clock is older than `max_age_seconds`. The clock
    starts at registration and restarts when the run gets its slot (`restart_clock`), so a run
    is never considered gone before its own deadline. Stale entries are swept on registration.
    """

    def __init__(self, max_age_seconds: float) -> None:
        self.max_age = max_age_seconds
        self._entries: dict[str, _RunningQuery] = {}
        self._lock = threading.Lock()

    def register(
        self,
        query_id: str,
        owner: UUID,
        cancel: threading.Event,
        admit: Callable[[], None] | None = None,
    ) -> bool:
        """Record a new run; False (nothing recorded) if a live run already uses this id.

        `admit` runs under the registry lock once the id is known to be free, so that the
        id check, `admit` (e.g. charging a quota) and the insert are one atomic step: if it
        raises, nothing is recorded and the exception propagates.
        """
        now = time.monotonic()
        with self._lock:
            self._sweep(now)
            if query_id in self._entries:
                return False
            if admit is not None:
                admit()
            self._entries[query_id] = _RunningQuery(owner, cancel, now)
            return True

    def restart_clock(self, query_id: str, cancel: threading.Event) -> None:
        """The run of this event starts now (it got its slot): its age counts from here."""
        with self._lock:
            entry = self._entries.get(query_id)
            if entry is not None and entry.cancel is cancel:
                self._entries[query_id] = replace(entry, registered_at=time.monotonic())

    def release(self, query_id: str, cancel: threading.Event) -> None:
        """Remove the entry of this run (not of a later run that reused the id)."""
        with self._lock:
            entry = self._entries.get(query_id)
            if entry is not None and entry.cancel is cancel:
                del self._entries[query_id]

    def cancel(self, query_id: str, owner: UUID) -> bool:
        """Stop a run of `owner`; False when there is no such live run of theirs."""
        with self._lock:
            entry = self._entries.get(query_id)
        if entry is None or entry.owner != owner or self._is_stale(entry, time.monotonic()):
            return False
        entry.cancel.set()
        return True

    def __contains__(self, query_id: object) -> bool:
        with self._lock:
            entry = self._entries.get(str(query_id))
            return entry is not None and not self._is_stale(entry, time.monotonic())

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def _is_stale(self, entry: _RunningQuery, now: float) -> bool:
        return entry.cancel.is_set() or now - entry.registered_at > self.max_age

    def _sweep(self, now: float) -> None:
        stale = [qid for qid, entry in self._entries.items() if self._is_stale(entry, now)]
        for qid in stale:
            del self._entries[qid]
