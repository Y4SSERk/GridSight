"""Questions that keep running while the user moves around the app.

A question used to be streamed inside the page's own script run, so leaving the page (or opening
another conversation) stopped it. Each question now runs as a `QueryJob`: a thread of this UI
session reads the API stream and records progress on the job; pages only *show* the job, and
store its answer in its conversation once it is done (`collect`). Stopping a job asks the API
to cancel the run (`POST /query/{id}/cancel`), which ends the workflow at its next step.

The thread never calls Streamlit: it only writes plain fields of its job.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import streamlit as st

from gridsight.ui import common as c
from gridsight.ui.api_client import ApiClient, ApiError

logger = logging.getLogger(__name__)

# A new job is awaited this long before the page renders: an instant answer (refusal,
# clarification) then shows directly instead of flashing a progress line.
_QUICK_WAIT_SECONDS = 0.2


@dataclass
class QueryJob:
    """One question in flight, and everything its stream reported so far."""

    conv_id: str
    question: str
    equipment_id: str
    images: list[tuple[str, bytes]]
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    started: float = field(default_factory=time.perf_counter)
    stage: str = "Sending your question"
    stages: list[str] = field(default_factory=list)
    draft: str = ""
    result: dict[str, Any] | None = None
    error: str = ""
    error_status: int = 0
    stopping: bool = False
    stopped: bool = False
    elapsed: float = 0.0
    done: threading.Event = field(default_factory=threading.Event)

    @property
    def running(self) -> bool:
        return not self.done.is_set()


def _run(job: QueryJob, api: ApiClient) -> None:
    """Thread body: read the answer stream into `job` (no Streamlit calls here)."""
    try:
        for event in api.ask_stream(job.question, job.equipment_id, job.images, query_id=job.id):
            kind = event.get("type")
            if kind == "stage":
                stage = str(event.get("text", "")).strip()
                if stage:
                    job.stage = stage
                    job.stages.append(stage)
            elif kind == "draft":
                job.draft = ""
            elif kind == "token":
                job.draft += str(event.get("text", ""))
            elif kind == "final":
                job.result = event
            elif kind == "cancelled":
                job.stopped = True
            elif kind == "error":
                job.error = f"{event.get('detail', 'unknown error')} (HTTP {event.get('status')})"
    except ApiError as exc:
        job.error_status = exc.status
        job.error = c.describe_api_error(exc, "The assistant could not answer")
    except Exception:
        logger.exception("Background question failed")
        job.error = "The assistant could not answer (unexpected error in the web app)."
    finally:
        job.elapsed = time.perf_counter() - job.started
        job.done.set()


def jobs() -> dict[str, QueryJob]:
    """This session's jobs, by conversation id (one question at a time per conversation)."""
    found: dict[str, QueryJob] = st.session_state.setdefault("query_jobs", {})
    return found


def running(conv_id: str | None) -> QueryJob | None:
    job = jobs().get(conv_id or "")
    return job if job is not None and job.running else None


def start(conv_id: str, question: str, images: list[tuple[str, bytes]], equipment_id: str) -> None:
    """Send a question; it keeps running whatever page the user opens next."""
    job = QueryJob(conv_id, question, equipment_id, images)
    jobs()[conv_id] = job
    threading.Thread(
        target=_run, args=(job, c.api()), name=f"ask-{job.id[:8]}", daemon=True
    ).start()
    job.done.wait(_QUICK_WAIT_SECONDS)


def stop(conv_id: str) -> None:
    """The Stop button: ask the API to cancel the run (its stream then ends by itself)."""
    job = running(conv_id)
    if job is None or job.stopping:
        return
    job.stopping = True
    job.stage = "Stopping"
    try:
        c.api().cancel_query(job.id)
    except ApiError as exc:
        # 404: the run already ended (its result arrives with the stream) or never started.
        if exc.status not in (0, 404):
            logger.warning("Could not stop query %s: %s", job.id, exc.detail)


def ticket_from_result(result: dict[str, Any]) -> dict[str, Any] | None:
    """The workflow's own proposal (ticket intent): already step 1 of the approval."""
    pending = result.get("pending_approval")
    if not pending or not pending.get("token"):
        return None
    return {
        "approval_id": pending["approval_id"],
        "token": pending["token"],
        "title": pending["title"],
        "description": pending["description"],
        "equipment_id": pending["equipment_id"],
        "expires_at": time.time() + c.APPROVAL_TTL_SECONDS,
        "state": "pending",
    }


def _thread_of(conv_id: str) -> list[dict[str, Any]] | None:
    for conv in c.conversations():
        if conv["id"] == conv_id:
            thread: list[dict[str, Any]] = conv["messages"]
            return thread
    return c.messages() if st.session_state.get("conversation_id") == conv_id else None


def collect() -> bool:
    """Store every finished job's answer in its conversation; True if any was stored.

    Runs in the script (any page), never in a job thread. An expired session found by a job
    sends the user back to the login page.
    """
    stored = False
    for conv_id, job in list(jobs().items()):
        if job.running:
            continue
        del jobs()[conv_id]
        if job.error_status == 401:
            c._show_api_error(ApiError(401, job.error), "The assistant could not answer")
        stopped = job.stopped or (job.stopping and job.result is None)
        result = None if stopped else job.result
        error = "" if stopped else job.error
        if result is None and not error and not stopped:
            error = "The answer stream ended without a result."
        thread = _thread_of(conv_id)
        if thread is None:  # the conversation was dropped from Recent meanwhile
            continue
        thread.append(
            {
                "role": "assistant",
                "question": job.question,
                "equipment_id": job.equipment_id,
                "result": result,
                "error": error,
                "stopped": stopped,
                "elapsed": job.elapsed,
                "had_images": bool(job.images),
                "ticket": ticket_from_result(result) if result else None,
            }
        )
        stored = True
    return stored
