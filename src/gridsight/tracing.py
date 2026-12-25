"""Opt-in LangSmith tracing of the LangGraph workflow, with secrets and photos redacted.

Tracing is scoped to each question with ``tracing_context``: GridSight never sets
``LANGSMITH_*`` variables in the process environment, and when tracing is off the scope
disables it explicitly, so a ``LANGSMITH_TRACING=true`` left in the shell cannot send a trace
through LangSmith's default client, which redacts nothing.

What a trace may hold, when enabled: the question, the evidence excerpts, the maintenance
history put in the prompt and the answer. What it never holds: approval tokens and other
secret-named fields, and the bytes of uploaded photos (replaced by their size).
``LANGSMITH_HIDE_CONTENT=true`` also drops every input and output.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from langsmith import Client
from langsmith.run_helpers import tracing_context
from langsmith.utils import LangSmithError

if TYPE_CHECKING:
    from gridsight.config import Settings

# Field names whose values are never traced, wherever they appear (case-insensitive).
_SECRET_KEYS = frozenset(
    {
        "token",
        "approval_token",
        "session_token",
        "api_key",
        "authorization",
        "password",
        "secret",
    }
)
REDACTED = "[REDACTED]"


def redact(value: Any) -> Any:
    """Return a copy of ``value`` without secret-named fields or raw bytes."""
    if isinstance(value, Mapping):
        return {
            k: REDACTED if str(k).lower() in _SECRET_KEYS else redact(v) for k, v in value.items()
        }
    if isinstance(value, list | tuple):
        return [redact(v) for v in value]
    if isinstance(value, bytes | bytearray | memoryview):
        return f"[{len(value)} bytes omitted]"
    return value


def _redact_run_data(data: dict[str, Any]) -> dict[str, Any]:
    return dict(redact(data))


def build_client(settings: Settings) -> Client:
    """LangSmith client that applies GridSight's redaction to every run it sends."""
    hide: Any = True if settings.langsmith_hide_content else _redact_run_data
    return Client(
        api_url=settings.langsmith_endpoint,
        api_key=settings.langsmith_api_key,
        hide_inputs=hide,
        hide_outputs=hide,
    )


class Tracer:
    """Per-question LangSmith scope (a no-op that also blocks ambient tracing when off)."""

    def __init__(self, settings: Settings, client: Client | None = None) -> None:
        self.enabled = settings.langsmith_tracing
        self.project = settings.langsmith_project
        self._client = client if client is not None or not self.enabled else build_client(settings)

    @contextmanager
    def scope(self, **metadata: Any) -> Iterator[None]:
        """Trace the workflow runs inside this block to the configured project."""
        if not self.enabled:
            with tracing_context(enabled=False):
                yield
            return
        with tracing_context(
            enabled=True,
            client=self._client,
            project_name=self.project,
            tags=["gridsight"],
            metadata=redact(metadata),
        ):
            yield


class LangSmithCheckError(RuntimeError):
    """LangSmith refused the key, or the test trace never appeared."""


def check_connection(
    settings: Settings, client: Client | None = None, wait_seconds: float = 45.0
) -> str:
    """Send one harmless test trace, read it back, and return the project's URL."""
    if client is None and not settings.langsmith_api_key:
        raise LangSmithCheckError("LANGSMITH_API_KEY is empty: paste your key in .env")
    client = client or build_client(settings)
    try:
        next(iter(client.list_projects(limit=1)), None)
    except LangSmithError as exc:
        raise LangSmithCheckError(
            f"{settings.langsmith_endpoint} refused the key. A key works only in the region of "
            "its account (US, EU, APAC, AWS): set LANGSMITH_ENDPOINT to the API address of "
            "that region, e.g. https://aws.api.smith.langchain.com"
        ) from exc
    run_id, now = uuid4(), datetime.now(UTC)
    client.create_run(
        name="gridsight_connection_check",
        inputs={"check": "sent by `gridsight check-langsmith`"},
        outputs={"ok": True},
        run_type="chain",
        project_name=settings.langsmith_project,
        id=run_id,
        start_time=now,
        end_time=now,
        tags=["gridsight", "connection-check"],
    )
    client.flush()
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            client.read_run(run_id)
            break
        except LangSmithError as exc:  # not indexed yet
            if time.monotonic() >= deadline:
                raise LangSmithCheckError(
                    f"the key is accepted, but the test trace {run_id} did not appear "
                    f"within {wait_seconds:.0f} s"
                ) from exc
            time.sleep(2)
    return client.read_project(project_name=settings.langsmith_project).url or ""
