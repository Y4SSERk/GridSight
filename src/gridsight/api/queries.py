"""The question endpoints: ask (/query), ask with a live stream (/query/stream), stop a run,
and turn a spoken question into text (/transcribe).

Admission control, the per-user quota and the stoppable-run registry are applied here, before
the workflow (`gridsight.application.ask`) runs in a worker thread.
"""

from __future__ import annotations

import json
import logging
import threading
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from gridsight import speech
from gridsight.api.deps import SvcDep, UserDep
from gridsight.api.schemas import QueryResponse, TranscriptOut, query_response
from gridsight.application import ask, ask_streaming
from gridsight.inference import ModelBusyError
from gridsight.security.auth import AuthError

if TYPE_CHECKING:
    import asyncio
    from collections.abc import AsyncIterator

    from gridsight.api.limits import QueryRateLimiter, RunningQueries
    from gridsight.application import Services
    from gridsight.orchestration.graph import AssistantState
    from gridsight.security.auth import Principal

logger = logging.getLogger("gridsight.api")
router = APIRouter()

_RETRY_AFTER = {"Retry-After": "10"}

MAX_IMAGES = 3

MAX_IMAGE_BYTES = 8 * 1024 * 1024

ALLOWED_IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp"}


@router.post("/query", response_model=QueryResponse)
async def query(
    request: Request,
    user: UserDep,
    svc: SvcDep,
    question: Annotated[str, Form(max_length=2000)] = "",
    equipment_id: Annotated[str, Form(max_length=100)] = "",
    document_ids: Annotated[list[str] | None, Form()] = None,
    images: Annotated[list[UploadFile] | None, File()] = None,
) -> QueryResponse:
    """Ask the assistant. Optional inspection photos (PNG/JPEG/WebP, <= 8 MB, max 3)."""
    image_bytes = await _read_query_inputs(question, images)
    eq_id = equipment_id.strip().upper()
    if eq_id and not user.can(eq_id, "read"):
        raise HTTPException(403, f"No access to equipment {eq_id}")
    # The quota is charged last, so that a refused question (403, 503) does not use it up.
    slots = _query_slots(request)
    _check_rate_limit(request, user)
    try:
        async with slots:
            state = await run_in_threadpool(
                ask, svc, user, question, equipment_id, image_bytes, document_ids or None
            )
    except AuthError as exc:
        raise HTTPException(403, str(exc)) from exc
    _raise_for_service_state(state)
    return query_response(state)


@router.post("/query/stream")
async def query_stream(
    request: Request,
    user: UserDep,
    svc: SvcDep,
    question: Annotated[str, Form(max_length=2000)] = "",
    equipment_id: Annotated[str, Form(max_length=100)] = "",
    document_ids: Annotated[list[str] | None, Form()] = None,
    images: Annotated[list[UploadFile] | None, File()] = None,
    query_id: Annotated[str | None, Form(max_length=64, pattern=r"^[A-Za-z0-9-]{8,64}$")] = None,
) -> StreamingResponse:
    """Ask the assistant and receive the answer as it is written (NDJSON, one event per line).

    Events: {"type": "stage", "text": ...} as each workflow step starts (for a live progress
    line), {"type": "draft"} when a generation starts (a citation repair starts a new one),
    {"type": "token", "text": ...} as text arrives, then {"type": "final", ...} with the same
    fields as /query, or {"type": "error", "status": ..., "detail": ...}. Draft text is NOT
    verified: clients must show it as a draft and replace it with the final answer.

    With a client-chosen `query_id`, `POST /query/{query_id}/cancel` stops the run; the stream
    then ends with {"type": "cancelled"}. A client that disconnects also stops its run.
    """
    image_bytes = await _read_query_inputs(question, images)
    eq_id = equipment_id.strip().upper()
    # Checked before streaming starts, so that a refusal is a plain HTTP 403.
    if eq_id and not user.can(eq_id, "read"):
        raise HTTPException(403, f"No access to equipment {eq_id}")
    slots = _query_slots(request)
    running: RunningQueries = request.app.state.running_queries
    cancel = threading.Event()
    # The quota is charged only once the question is accepted (not for a 503 or 409): with a
    # query id, the id check, the charge and the registration are one atomic step.
    if query_id:
        admitted = running.register(
            query_id, user.user_id, cancel, admit=lambda: _check_rate_limit(request, user)
        )
        if not admitted:
            raise HTTPException(409, "A query with this id is already running")
    else:
        _check_rate_limit(request, user)

    async def events() -> AsyncIterator[str]:
        # The outer `finally` frees the query id however the stream ends, including a client
        # that disconnects while still waiting for a slot (the wait is then cancelled).
        try:
            # The slot is taken inside the generator so it is always released, even if the
            # client disconnects; a request racing past the check above waits for a slot.
            await slots.acquire()
            if query_id:
                running.restart_clock(query_id, cancel)  # the run's deadline starts about now
            try:
                answer = _answer_events(
                    svc, user, question, equipment_id, image_bytes, document_ids, cancel
                )
                async for line in answer:
                    yield line
            finally:
                slots.release()
        finally:
            cancel.set()  # a client that left early stops its run (no-op once it is done)
            if query_id:
                running.release(query_id, cancel)

    return StreamingResponse(events(), media_type="application/x-ndjson")


async def _answer_events(
    svc: Services,
    user: Principal,
    question: str,
    equipment_id: str,
    image_bytes: list[bytes],
    document_ids: list[str] | None,
    cancel: threading.Event,
) -> AsyncIterator[str]:
    """The NDJSON events of one streamed answer (see `query_stream`)."""
    try:
        stream = ask_streaming(
            svc, user, question, equipment_id, image_bytes, document_ids or None, cancel
        )
        async for kind, payload in iterate_in_threadpool(stream):
            if kind == "stage":
                yield _ndjson({"type": "stage", "text": payload})
            elif kind == "draft":
                yield _ndjson({"type": "draft"})
            elif kind == "token":
                yield _ndjson({"type": "token", "text": payload})
            elif payload.get("cancelled"):
                yield _ndjson({"type": "cancelled"})
            else:
                try:
                    _raise_for_service_state(payload)
                except HTTPException as exc:
                    yield _ndjson(
                        {"type": "error", "status": exc.status_code, "detail": exc.detail}
                    )
                else:
                    final = query_response(payload).model_dump(mode="json")
                    yield _ndjson({"type": "final", **final})
    except AuthError as exc:
        yield _ndjson({"type": "error", "status": 403, "detail": str(exc)})
    except Exception:
        logger.exception("Streaming query failed")
        yield _ndjson({"type": "error", "status": 500, "detail": "Internal error"})


@router.post("/transcribe", response_model=TranscriptOut)
async def transcribe(
    request: Request, user: UserDep, svc: SvcDep, audio: Annotated[UploadFile, File()]
) -> TranscriptOut:
    """Turn a spoken question into text (WAV, Ogg, WebM, MP3, M4A; <= 8 MB and
    SPEECH_MAX_SECONDS).

    Clients show the transcript for correction, then send it to /query like a typed question,
    so the guard and the audit apply to the words actually asked. Counts against the quota.
    """
    content_type = (audio.content_type or "").split(";")[0].strip()
    if not content_type.startswith("audio/") and content_type != "video/webm":
        raise HTTPException(415, f"Unsupported audio type {content_type}")
    data = await audio.read(speech.MAX_AUDIO_BYTES + 1)
    if len(data) > speech.MAX_AUDIO_BYTES:
        raise HTTPException(413, "Recording too large")
    slots = _query_slots(request)
    _check_rate_limit(request, user)
    async with slots:
        try:
            heard = await run_in_threadpool(speech.transcribe_before, svc.settings, data)
        except speech.AudioRejectedError as exc:
            raise HTTPException(422, str(exc)) from exc
        except ModelBusyError as exc:
            raise HTTPException(503, "Assistant busy, retry shortly", _RETRY_AFTER) from exc
    return TranscriptOut(
        text=heard.text, language=heard.language, duration_seconds=heard.duration_seconds
    )


@router.post("/query/{query_id}/cancel", status_code=204)
def cancel_query(query_id: str, request: Request, user: UserDep) -> None:
    """Stop one of the caller's own running queries (the Stop button). 404 for any other id."""
    running: RunningQueries = request.app.state.running_queries
    if not running.cancel(query_id, user.user_id):
        raise HTTPException(404, "No such running query")


def _ndjson(event: dict[str, Any]) -> str:
    return json.dumps(event, ensure_ascii=False) + "\n"


async def _read_query_inputs(question: str, images: list[UploadFile] | None) -> list[bytes]:
    """Validate the uploaded photos and require a question or an image."""
    image_bytes: list[bytes] = []
    for upload in (images or [])[: MAX_IMAGES + 1]:
        if upload.content_type not in ALLOWED_IMAGE_TYPES:
            raise HTTPException(415, f"Unsupported image type {upload.content_type}")
        data = await upload.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "Image too large")
        image_bytes.append(data)
    if len(image_bytes) > MAX_IMAGES:
        raise HTTPException(413, f"At most {MAX_IMAGES} images")
    if not question.strip() and not image_bytes:
        raise HTTPException(422, "Provide a question or at least one image")
    return image_bytes


def _check_rate_limit(request: Request, user: Principal) -> None:
    """Per-user query quota (QUERY_RATE_LIMIT_PER_MINUTE): 429 + Retry-After beyond it."""
    limiter: QueryRateLimiter = request.app.state.query_limiter
    wait = limiter.retry_after(user.user_id)
    if wait:
        raise HTTPException(
            429, "Too many questions, wait before asking again", {"Retry-After": str(wait)}
        )


def _query_slots(request: Request) -> asyncio.Semaphore:
    """Admission control: shed with 503 instead of queueing when every slot is taken."""
    slots: asyncio.Semaphore = request.app.state.query_slots
    if slots.locked():
        raise HTTPException(503, "Assistant busy, retry shortly", headers=_RETRY_AFTER)
    return slots


def _raise_for_service_state(state: AssistantState) -> None:
    if state.get("overloaded"):
        raise HTTPException(503, "Assistant busy, retry shortly", headers=_RETRY_AFTER)
    if state.get("misconfigured"):
        raise HTTPException(503, f"Service misconfigured: {state.get('error_detail', '')}")
