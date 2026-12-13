"""GridSight HTTP API (FastAPI): the single authenticated boundary for all clients.

Run:  uv run uvicorn gridsight.api.app:app --host 0.0.0.0 --port 8000

Every endpoint except /health, /metrics and /auth/login requires `Authorization: Bearer <token>`.
User identity and access groups are resolved server-side from the session; clients cannot
choose them.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Annotated, Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from sqlalchemy import text
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from gridsight import __version__
from gridsight.application import (
    Services,
    ask,
    ask_streaming,
    build_services,
    warm_up_models,
)
from gridsight.config import get_settings
from gridsight.observability import METRICS, configure_logging
from gridsight.security.auth import AuthError, Principal

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from gridsight.orchestration.graph import AssistantState
    from gridsight.retrieval.citation import CitationReport

logger = logging.getLogger("gridsight.api")

_RETRY_AFTER = {"Retry-After": "10"}
# Client-supplied request IDs are logged and echoed back: accept only short, plain tokens so
# that a caller cannot inject forged log lines or oversized values.
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
# Interactive API docs load their assets from a CDN; every other response forbids all content.
_DOCS_PATHS = frozenset({"/docs", "/docs/oauth2-redirect", "/redoc"})
_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
}
_CSP = "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
_HSTS = "max-age=31536000; includeSubDomains"
MAX_IMAGES = 3
MAX_IMAGE_BYTES = 8 * 1024 * 1024
ALLOWED_IMAGE_TYPES = {"image/png", "image/jpeg", "image/webp"}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    if not hasattr(app.state, "services"):
        app.state.services = build_services(settings)
    # Admission control: queries beyond this many in flight are shed with 503 instead of
    # queueing in the worker pool (which would also starve /health).
    app.state.query_slots = asyncio.Semaphore(app.state.services.settings.max_concurrent_queries)
    app.state.query_limiter = QueryRateLimiter(
        app.state.services.settings.query_rate_limit_per_minute
    )
    # Load the models in the background: the API (and /health) answers right away.
    threading.Thread(
        target=warm_up_models, args=(app.state.services,), name="model-warm-up", daemon=True
    ).start()
    yield


app = FastAPI(title="GridSight API", version=__version__, lifespan=lifespan)
_bearer = HTTPBearer(auto_error=False)


@app.middleware("http")
async def request_context(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    supplied = request.headers.get("x-request-id", "")
    request_id = supplied if _REQUEST_ID.fullmatch(supplied) else uuid.uuid4().hex[:16]
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["x-request-id"] = request_id
        _add_security_headers(request, response)
        return response
    finally:
        elapsed = time.perf_counter() - start
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        METRICS.observe_request(request.method, path, status, elapsed)
        logger.info(
            "request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": path,
                "status": status,
                "duration_ms": round(elapsed * 1000, 1),
            },
        )


def _add_security_headers(request: Request, response: Response) -> None:
    """Browser hardening on every response; HSTS only once the request arrived over HTTPS."""
    for name, value in _SECURITY_HEADERS.items():
        response.headers.setdefault(name, value)
    if request.url.path not in _DOCS_PATHS:
        response.headers.setdefault("Content-Security-Policy", _CSP)
    # Responses may carry session tokens or private documents: never store them in shared
    # caches. Endpoints that allow private caching (figures, PDFs) set their own header.
    response.headers.setdefault("Cache-Control", "no-store")
    # The scheme is https only when the TLS proxy says so (trusted via --forwarded-allow-ips).
    if request.url.scheme == "https":
        response.headers.setdefault("Strict-Transport-Security", _HSTS)


class QueryRateLimiter:
    """Per-user sliding window on queries (one API process; the API runs a single worker).

    Admission control (MAX_CONCURRENT_QUERIES) protects the server; this stops one account
    from taking every slot, minute after minute, away from its colleagues.
    """

    def __init__(self, per_minute: int, window_seconds: float = 60.0) -> None:
        self.per_minute = per_minute
        self.window = window_seconds
        self._hits: dict[uuid.UUID, list[float]] = {}
        self._lock = threading.Lock()

    def retry_after(self, user_id: uuid.UUID) -> int:
        """Record a query; 0 when allowed, else the seconds to wait (nothing is recorded)."""
        if self.per_minute <= 0:
            return 0
        now = time.monotonic()
        with self._lock:
            hits = [t for t in self._hits.get(user_id, []) if now - t < self.window]
            if len(hits) >= self.per_minute:
                self._hits[user_id] = hits
                return max(1, int(self.window - (now - hits[0])) + 1)
            hits.append(now)
            self._hits[user_id] = hits
            return 0


# ------------------------------------------------------------------------------ dependencies


def services(request: Request) -> Services:
    svc: Services = request.app.state.services
    return svc


def principal(
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    svc: Annotated[Services, Depends(services)],
) -> Principal:
    if creds is None:
        raise HTTPException(401, "Missing bearer token", headers={"WWW-Authenticate": "Bearer"})
    try:
        return svc.auth.authenticate(creds.credentials)
    except AuthError as exc:
        raise HTTPException(401, str(exc), headers={"WWW-Authenticate": "Bearer"}) from exc


def require(p: Principal, equipment_id: str, permission: str) -> None:
    if not p.can(equipment_id, permission):
        raise HTTPException(403, f"Permission '{permission}' denied on {equipment_id}")


SvcDep = Annotated[Services, Depends(services)]
UserDep = Annotated[Principal, Depends(principal)]

# ------------------------------------------------------------------------------ schemas


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=200)


class LoginResponse(BaseModel):
    token: str
    username: str
    role: str
    access_groups: list[str]


class EvidenceOut(BaseModel):
    element_id: str
    document_id: str
    page_number: int
    element_type: str
    content_text: str
    score: float
    has_asset: bool
    match_type: str = ""


class CitationIssueOut(BaseModel):
    citation: str
    status: str
    details: str


class CitationReportOut(BaseModel):
    is_valid: bool
    total_citations: int
    valid_count: int
    invalid_count: int
    invalid_citations: list[CitationIssueOut]
    unsupported_claims: list[dict[str, Any]]


class QueryResponse(BaseModel):
    intent: str | None
    blocked: bool
    answer: str
    evidence: list[EvidenceOut]
    citations_valid: bool | None
    citation_status: str | None
    pending_approval: dict[str, Any] | None
    model_calls: int
    refusal_reason: str = ""
    citation_report: CitationReportOut | None = None


class TicketProposal(BaseModel):
    equipment_id: str = Field(min_length=1, max_length=100)
    title: str = Field(min_length=3, max_length=500)
    description: str = Field(min_length=3, max_length=5000)


class TicketCreate(TicketProposal):
    approval_id: uuid.UUID
    approval_token: str = Field(min_length=20, max_length=200)


# ------------------------------------------------------------------------------ endpoints


def _expected_embedding_model(svc: Services) -> str:
    from gridsight.ingestion.embedder import embedding_model_id

    cfg = svc.settings
    return embedding_model_id(
        cfg.text_embedding_model,
        cfg.visual_embedding_model,
        cfg.text_embedding_revision,
        cfg.visual_embedding_revision,
    )


def _index_model_mismatches(svc: Services) -> list[str]:
    """Active revisions embedded by other models than the ones this server is configured with."""
    expected = _expected_embedding_model(svc)
    return [
        f"{info['document_id']} rev {info['revision']} ({info.get('embedding_model')})"
        for info in svc.postgres.get_active_revisions().values()
        if info.get("embedding_model") != expected
    ]


_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def _is_trusted_observer(
    request: Request, creds: HTTPAuthorizationCredentials | None, svc: Services
) -> bool:
    """Local callers and logged-in users may see diagnostic details; anonymous callers may not."""
    if request.client and request.client.host in _LOOPBACK:
        return True
    if creds is None:
        return False
    try:
        svc.auth.authenticate(creds.credentials)
    except AuthError:
        return False
    return True


@app.get("/health")
def health(
    request: Request,
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    svc: SvcDep,
) -> JSONResponse:
    """Dependency + index consistency check: HTTP 200 when ok, 503 when degraded.

    The status code matters: Docker healthchecks and load balancers only read it, so a
    misconfigured instance must not look healthy. Details (document IDs, revision labels) are
    shown only to local callers and authenticated users.
    """
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    for name, probe in (
        ("postgres", lambda: svc.postgres.engine.connect().close()),
        ("qdrant", svc.qdrant.client.get_collections),
        ("minio", svc.minio.client.list_buckets),
    ):
        try:
            probe()
            checks[name] = True
        except Exception:  # noqa: BLE001 - any failure of a probe means "unhealthy"
            checks[name] = False
    if checks["postgres"]:
        mismatched = _index_model_mismatches(svc)
        checks["index_models"] = not mismatched
        if mismatched:
            details["index_models"] = {
                "server_embedding_model": _expected_embedding_model(svc),
                "mismatched_revisions": mismatched,
            }
    healthy = all(checks.values())
    body: dict[str, Any] = {"status": "ok" if healthy else "degraded", "checks": checks}
    if details and _is_trusted_observer(request, creds, svc):
        body["details"] = details
    return JSONResponse(body, status_code=200 if healthy else 503)


@app.get("/metrics", response_class=PlainTextResponse)
def metrics(
    request: Request,
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    svc: SvcDep,
) -> str:
    """Prometheus metrics: bearer METRICS_TOKEN when configured, else loopback clients only."""
    token = svc.settings.metrics_token
    if token:
        if creds is None or not hmac.compare_digest(creds.credentials, token):
            raise HTTPException(401, "Invalid metrics token")
    elif not request.client or request.client.host not in _LOOPBACK:
        raise HTTPException(403, "Metrics are only served locally unless METRICS_TOKEN is set")
    return METRICS.render()


@app.post("/auth/login", response_model=LoginResponse)
def login(body: LoginRequest, request: Request, svc: SvcDep) -> LoginResponse:
    try:
        client_ip = request.client.host if request.client else None
        token, p = svc.auth.login(body.username, body.password, client_ip)
    except AuthError as exc:
        if "Too many failed attempts" in str(exc):
            raise HTTPException(
                429,
                f"Too many failed attempts; locked for {svc.settings.login_lockout_minutes} minutes",
            ) from exc
        raise HTTPException(401, "Invalid credentials") from exc
    return LoginResponse(
        token=token, username=p.username, role=p.role, access_groups=p.access_groups
    )


@app.post("/auth/logout", status_code=204)
def logout(
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)], svc: SvcDep
) -> None:
    if creds is not None:
        svc.auth.logout(creds.credentials)


@app.get("/me")
def me(user: UserDep) -> dict[str, Any]:
    return {
        "user_id": str(user.user_id),
        "username": user.username,
        "role": user.role,
        "access_groups": user.access_groups,
        "equipment_permissions": user.equipment_permissions,
    }


@app.get("/documents")
def documents(user: UserDep, svc: SvcDep) -> list[dict[str, Any]]:
    docs = svc.postgres.list_documents()
    return [
        {
            "document_id": d["document_id"],
            "title": d["title"],
            "equipment_family": d["equipment_family"],
            "active_revision": d["revision"],
        }
        for d in docs
        if set(d["access_groups"] or []) & set(user.access_groups)
    ]


@app.get("/documents/{document_id}/pdf")
def document_pdf(document_id: str, user: UserDep, svc: SvcDep) -> Response:
    """The source PDF of a document's active revision, only if the user may read the document."""
    if not svc.postgres.get_active_revisions([document_id], user.access_groups):
        raise HTTPException(404, "Document not found")
    revision = svc.postgres.get_active_revision(document_id)
    key = revision.get("minio_pdf_key") if revision else None
    if not revision or not key:
        raise HTTPException(404, "Document not found")
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", f"{document_id}-rev{revision['revision']}")
    return Response(
        content=svc.minio.download_bytes(str(key)),
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="{safe_name}.pdf"',
            "Cache-Control": "private, max-age=300",
        },
    )


@app.post("/query", response_model=QueryResponse)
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
    return _query_response(state)


@app.post("/query/stream")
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
    cancel = threading.Event()
    # The quota is charged only once the question is accepted (not for a 503 or 409).
    if query_id:
        with _RUNNING_LOCK:
            running = _RUNNING.get(query_id)
            # An entry whose run was stopped is stale: a stream that never started (client
            # gone before the first read) cannot clean up after itself.
            if running is not None and not running[1].is_set():
                raise HTTPException(409, "A query with this id is already running")
            _check_rate_limit(request, user)
            _RUNNING[query_id] = (user.user_id, cancel)
    else:
        _check_rate_limit(request, user)

    async def events() -> AsyncIterator[str]:
        # The outer `finally` frees the query id however the stream ends, including a client
        # that disconnects while still waiting for a slot (the wait is then cancelled).
        try:
            # The slot is taken inside the generator so it is always released, even if the
            # client disconnects; a request racing past the check above waits for a slot.
            await slots.acquire()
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
                with _RUNNING_LOCK:
                    if _RUNNING.get(query_id, (None, None))[1] is cancel:
                        _RUNNING.pop(query_id, None)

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
                    final = _query_response(payload).model_dump(mode="json")
                    yield _ndjson({"type": "final", **final})
    except AuthError as exc:
        yield _ndjson({"type": "error", "status": 403, "detail": str(exc)})
    except Exception:
        logger.exception("Streaming query failed")
        yield _ndjson({"type": "error", "status": 500, "detail": "Internal error"})


# Streamed queries that their client can still stop: query_id -> (owner, cancel event).
_RUNNING: dict[str, tuple[uuid.UUID, threading.Event]] = {}
_RUNNING_LOCK = threading.Lock()


@app.post("/query/{query_id}/cancel", status_code=204)
def cancel_query(query_id: str, user: UserDep) -> None:
    """Stop one of the caller's own running queries (the Stop button). 404 for any other id."""
    with _RUNNING_LOCK:
        running = _RUNNING.get(query_id)
    if running is None or running[0] != user.user_id:
        raise HTTPException(404, "No such running query")
    running[1].set()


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


def _query_response(state: AssistantState) -> QueryResponse:
    report = state.get("citation_report")
    tracker = state.get("budget_tracker")
    intent = state.get("intent")

    return QueryResponse(
        intent=intent,
        blocked=bool(state.get("is_blocked")),
        answer=state.get("final_response", ""),
        evidence=[
            EvidenceOut(
                element_id=e.element_id,
                document_id=e.document_id,
                page_number=e.page_number,
                element_type=e.element_type.value,
                content_text=e.content_text,
                score=e.score,
                has_asset=bool(e.minio_asset_key),
                match_type=e.match_type.value,
            )
            for e in state.get("retrieved_evidence", [])
        ],
        citations_valid=report.is_valid if report else None,
        citation_status=report.verification_status if report else None,
        pending_approval=state.get("pending_approval"),
        model_calls=tracker.current_calls if tracker else 0,
        refusal_reason=str(state.get("refusal_reason") or ""),
        citation_report=_citation_report_out(report) if report else None,
    )


def _citation_report_out(report: CitationReport) -> CitationReportOut:
    return CitationReportOut(
        is_valid=report.is_valid,
        total_citations=report.total_citations,
        valid_count=report.valid_count,
        invalid_count=report.invalid_count,
        invalid_citations=[
            CitationIssueOut(citation=r.citation, status=r.status, details=r.details)
            for r in report.results
            if not r.is_valid
        ],
        unsupported_claims=report.unsupported_claims,
    )


def _visible_asset_key(svc: Services, user: Principal, document_id: str, element_id: str) -> str:
    """MinIO key of a figure in an active revision the user may read (404 otherwise)."""
    scope = svc.postgres.get_active_revisions([document_id], user.access_groups)
    with svc.postgres.engine.connect() as conn:
        key = conn.execute(
            text(
                """
                SELECT minio_asset_key FROM elements
                WHERE revision_id = ANY(:revs) AND element_id = :eid
                  AND access_groups && CAST(:groups AS varchar[]) AND minio_asset_key IS NOT NULL
                """
            ),
            {"revs": list(scope), "eid": element_id, "groups": user.access_groups},
        ).scalar()
    if not key:
        raise HTTPException(404, "Asset not found")
    return str(key)


@app.get("/assets/{document_id}/{element_id}")
def asset_url(document_id: str, element_id: str, user: UserDep, svc: SvcDep) -> dict[str, str]:
    """Short-lived presigned URL for a figure, only if the element is visible to the user."""
    key = _visible_asset_key(svc, user, document_id, element_id)
    return {"url": svc.minio.get_presigned_url(key, expires_seconds=300)}


@app.get("/assets/{document_id}/{element_id}/image")
def asset_image(document_id: str, element_id: str, user: UserDep, svc: SvcDep) -> Response:
    """The figure itself (for clients that cannot reach MinIO directly, e.g. the web UI)."""
    key = _visible_asset_key(svc, user, document_id, element_id)
    data = svc.minio.download_bytes(key)
    media = "image/jpeg" if key.lower().endswith((".jpg", ".jpeg")) else "image/png"
    return Response(
        content=data, media_type=media, headers={"Cache-Control": "private, max-age=300"}
    )


@app.get("/platform/status")
def platform_status(user: UserDep, svc: SvcDep) -> dict[str, Any]:
    """Active revisions the user may read, with their indexed vector counts, and the bucket."""
    q = svc.qdrant
    documents = [
        {
            "document_id": d["document_id"],
            "title": d["title"],
            "active_revision": d["revision"],
            "revision_id": str(d["revision_id"]) if d["revision_id"] else None,
            "text_vectors": q.count_revision_points(q.TEXT_COLLECTION, d["revision_id"])
            if d["revision_id"]
            else 0,
            "visual_vectors": q.count_revision_points(q.VISUAL_COLLECTION, d["revision_id"])
            if d["revision_id"]
            else 0,
        }
        for d in svc.postgres.list_documents()
        if set(d["access_groups"] or []) & set(user.access_groups)
    ]
    bucket = svc.minio.BUCKET_DOCUMENTS
    return {
        "documents": documents,
        "bucket": bucket,
        "bucket_exists": svc.minio.client.bucket_exists(bucket),
    }


@app.get("/equipment/{equipment_id}/history")
def equipment_history(equipment_id: str, user: UserDep, svc: SvcDep) -> list[dict[str, Any]]:
    require(user, equipment_id, "read")
    return svc.mcp.get_equipment_history(equipment_id)


@app.get("/equipment/{equipment_id}/tickets")
def open_tickets(equipment_id: str, user: UserDep, svc: SvcDep) -> list[dict[str, Any]]:
    require(user, equipment_id, "read")
    return svc.mcp.get_open_tickets(equipment_id)


@app.post("/tickets/proposals")
def propose_ticket(body: TicketProposal, user: UserDep, svc: SvcDep) -> dict[str, Any]:
    """Step 1 of human-in-the-loop: issue a 5-minute single-use approval for this content."""
    require(user, body.equipment_id, "ticket_create")
    approval_id, token = svc.approvals.create_approval_request(
        user_id=user.user_id,
        equipment_id=body.equipment_id,
        action="create_ticket",
        title=body.title,
        description=body.description,
    )
    return {"approval_id": str(approval_id), "approval_token": token, "expires_in_seconds": 300}


@app.post("/tickets", status_code=201)
def create_ticket(body: TicketCreate, user: UserDep, svc: SvcDep) -> dict[str, Any]:
    """Step 2: the user explicitly confirms; the ticket is created atomically."""
    require(user, body.equipment_id, "ticket_create")
    result = svc.mcp.create_ticket(
        equipment_id=body.equipment_id,
        title=body.title,
        description=body.description,
        approval_token=body.approval_token,
        approval_id=body.approval_id,
        user_id=user.user_id,
    )
    if result["status_code"] == "rejected":
        raise HTTPException(403, result["error"])
    return result
