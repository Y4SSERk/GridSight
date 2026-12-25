"""GridSight HTTP API (FastAPI): the single authenticated boundary for all clients.

Run:  uv run uvicorn gridsight.api.app:app --host 0.0.0.0 --port 8000

Every endpoint except /health, /metrics and /auth/login requires `Authorization: Bearer <token>`.
User identity and access groups are resolved server-side from the session; clients cannot
choose them.
"""

from __future__ import annotations

import asyncio
import hmac
import logging
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from gridsight import __version__
from gridsight.api import queries, telegram
from gridsight.api.deps import BearerDep, SvcDep, UserDep, require
from gridsight.api.limits import QueryRateLimiter, RunningQueries
from gridsight.api.schemas import (
    LoginRequest,
    LoginResponse,
    TicketCreate,
    TicketProposal,
)
from gridsight.application import (
    Services,
    build_services,
    warm_up_models,
)
from gridsight.channels.telegram import TelegramBot, TelegramClient, TelegramStore
from gridsight.config import get_settings
from gridsight.observability import METRICS, configure_logging
from gridsight.security.auth import AuthError, LoginLockedError, Principal

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable

    from fastapi.security import HTTPAuthorizationCredentials


logger = logging.getLogger("gridsight.api")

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
# A run cannot outlive its deadline; past this margin a registered query id is surely stale.
_RUN_GRACE_SECONDS = 60


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    if not hasattr(app.state, "services"):
        app.state.services = build_services(settings)
    # Admission control: queries beyond this many in flight are shed with 503 instead of
    # queueing in the worker pool (which would also starve /health).
    app.state.query_slots = asyncio.Semaphore(app.state.services.settings.max_concurrent_queries)
    cfg = app.state.services.settings
    app.state.query_limiter = QueryRateLimiter(cfg.query_rate_limit_per_minute)
    app.state.running_queries = RunningQueries(cfg.query_timeout_seconds + _RUN_GRACE_SECONDS)
    app.state.telegram_bot = None
    stop_telegram = threading.Event()
    if cfg.telegram_enabled:
        app.state.telegram_bot = TelegramBot(
            app.state.services,
            TelegramClient(cfg),
            TelegramStore(app.state.services.postgres.engine, cfg.approval_secret_key),
            app.state.query_limiter,  # one quota per user, whichever channel asks
        )
        threading.Thread(
            target=app.state.telegram_bot.poll,
            args=(stop_telegram,),
            name="telegram-poll",
            daemon=True,
        ).start()
    # Load the models in the background: the API (and /health) answers right away.
    threading.Thread(
        target=warm_up_models, args=(app.state.services,), name="model-warm-up", daemon=True
    ).start()
    try:
        yield
    finally:
        stop_telegram.set()


app = FastAPI(title="GridSight API", version=__version__, lifespan=lifespan)
app.include_router(queries.router)
app.include_router(telegram.router)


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
    creds: BearerDep,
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
        try:
            mismatched = _index_model_mismatches(svc)
            if mismatched:
                details["index_models"] = {
                    "server_embedding_model": _expected_embedding_model(svc),
                    "mismatched_revisions": mismatched,
                }
        except Exception:
            logger.exception("Index model check failed")
            mismatched = ["(index model check failed: see the server log)"]
        checks["index_models"] = not mismatched
    healthy = all(checks.values())
    body: dict[str, Any] = {"status": "ok" if healthy else "degraded", "checks": checks}
    if details and _is_trusted_observer(request, creds, svc):
        body["details"] = details
    return JSONResponse(body, status_code=200 if healthy else 503)


@app.get("/metrics", response_class=PlainTextResponse)
def metrics(
    request: Request,
    creds: BearerDep,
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
    except LoginLockedError as exc:
        raise HTTPException(
            429,
            f"Too many failed attempts; locked for {svc.settings.login_lockout_minutes} minutes",
        ) from exc
    except AuthError as exc:
        raise HTTPException(401, "Invalid credentials") from exc
    return LoginResponse(
        token=token, username=p.username, role=p.role, access_groups=p.access_groups
    )


@app.post("/auth/logout", status_code=204)
def logout(creds: BearerDep, svc: SvcDep) -> None:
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


def _visible_asset_key(svc: Services, user: Principal, document_id: str, element_id: str) -> str:
    """MinIO key of a figure in an active revision the user may read (404 otherwise)."""
    scope = svc.postgres.get_active_revisions([document_id], user.access_groups)
    key = svc.postgres.find_asset_key(list(scope), element_id, user.access_groups)
    if not key:
        raise HTTPException(404, "Asset not found")
    return key


@app.get("/assets/{document_id}/{element_id}/image")
def asset_image(document_id: str, element_id: str, user: UserDep, svc: SvcDep) -> Response:
    """The figure itself, only if the element is visible to the user (MinIO stays private)."""
    key = _visible_asset_key(svc, user, document_id, element_id)
    data = svc.minio.download_bytes(key)
    media = "image/jpeg" if key.lower().endswith((".jpg", ".jpeg")) else "image/png"
    return Response(
        content=data, media_type=media, headers={"Cache-Control": "private, max-age=300"}
    )


@app.get("/platform/status")
def platform_status(user: UserDep, svc: SvcDep) -> dict[str, Any]:
    """Active revisions the user may read, with their vector counts; the bucket; who answers."""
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
        # In order: the first one receives the questions, the next ones are fallbacks.
        "answer_providers": svc.settings.usable_llm_providers,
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
