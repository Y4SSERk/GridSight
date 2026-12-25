"""Application layer shared by every front-end (HTTP API, Streamlit UI).

Service wiring and the "ask the assistant" use case live here once, so authorization checks,
audit journaling and metrics cannot diverge between clients.
"""

from __future__ import annotations

import hashlib
import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from gridsight.config import Settings, get_settings
from gridsight.inference import QUERY_CANCEL
from gridsight.mcp.server import MaintenanceMCPService
from gridsight.observability import METRICS, STAGE_TIMINGS
from gridsight.orchestration.graph import WorkflowOrchestrator
from gridsight.orchestration.model_chain import MODEL_PROVIDERS
from gridsight.orchestration.model_client import TOKEN_SINK
from gridsight.security.approval import ApprovalManager
from gridsight.security.auth import AuthError, AuthService, audit
from gridsight.storage.minio import MinIOStorageAdapter
from gridsight.storage.postgres import PostgresStorageAdapter
from gridsight.storage.qdrant import QdrantStorageAdapter

if TYPE_CHECKING:
    from collections.abc import Iterator

    from gridsight.orchestration.graph import AssistantState
    from gridsight.security.auth import Principal

logger = logging.getLogger(__name__)


@dataclass
class Services:
    settings: Settings
    auth: AuthService
    postgres: PostgresStorageAdapter
    qdrant: QdrantStorageAdapter
    minio: MinIOStorageAdapter
    approvals: ApprovalManager
    mcp: MaintenanceMCPService
    orchestrator: WorkflowOrchestrator


def build_services(settings: Settings | None = None) -> Services:
    """Wire every service once, sharing one PostgreSQL pool."""
    cfg = settings or get_settings()
    postgres = PostgresStorageAdapter(cfg)
    approvals = ApprovalManager(cfg, engine=postgres.engine)
    mcp_svc = MaintenanceMCPService(cfg, engine=postgres.engine, approval_manager=approvals)
    return Services(
        settings=cfg,
        auth=AuthService(cfg, engine=postgres.engine),
        postgres=postgres,
        qdrant=QdrantStorageAdapter(cfg),
        minio=MinIOStorageAdapter(cfg),
        approvals=approvals,
        mcp=mcp_svc,
        orchestrator=WorkflowOrchestrator(cfg, mcp_service=mcp_svc, approval_manager=approvals),
    )


def warm_up_models(svc: Services) -> None:
    """Load the embedders, the reranker and a local answer model before the first question.

    Without this, the first user after a restart waits for several GB of weights to load.
    Runs in a background thread at API startup; a query arriving meanwhile waits on the model
    lock (bounded by its deadline). Failures are logged, not raised: the models then load on
    first use, as before, and that query reports the real error.
    """
    retrieval = svc.orchestrator.retrieval
    for name, component in (
        ("embedder", retrieval.embedder),
        ("reranker", retrieval.reranker),
        ("answer model", svc.orchestrator.model_client),
    ):
        warm = getattr(component, "warm_up", None)
        if warm is None:
            continue
        start = time.perf_counter()
        try:
            warm()
        except Exception:
            logger.exception("Warm-up of %s failed; it will load on first use", name)
        else:
            logger.info("Warm-up of %s done in %.1f s", name, time.perf_counter() - start)


def ask(
    svc: Services,
    user: Principal,
    question: str,
    equipment_id: str = "",
    images: list[bytes] | None = None,
    document_ids: list[str] | None = None,
) -> AssistantState:
    """Run the assistant for an authenticated user, with authorization, metrics and audit.

    Raises AuthError if the user may not read `equipment_id`.
    """
    eq_id = equipment_id.strip().upper()
    if eq_id and not user.can(eq_id, "read"):
        raise AuthError(f"No access to equipment {eq_id}")
    imgs = [i for i in (images or []) if i]

    start = time.perf_counter()
    providers: list[str] = []  # filled by the model chain: which provider wrote each draft
    providers_token = MODEL_PROVIDERS.set(providers)
    stages: dict[str, float] = {}  # filled by `timed`: milliseconds per step
    stages_token = STAGE_TIMINGS.set(stages)
    try:
        state = svc.orchestrator.run(
            query=question,
            user_id=user.user_id,
            access_groups=user.access_groups,
            equipment_id=eq_id,
            equipment_permissions=user.equipment_permissions.get(eq_id, []),
            images=imgs,
            document_ids=document_ids or None,
        )
    finally:
        STAGE_TIMINGS.reset(stages_token)
        MODEL_PROVIDERS.reset(providers_token)
    elapsed = time.perf_counter() - start
    report = state.get("citation_report")
    intent = state.get("intent")
    cancelled = bool(state.get("cancelled"))
    METRICS.observe_query(
        "cancelled" if cancelled else str(intent or "blocked"),
        elapsed,
        report.is_valid if report else None,
    )

    with svc.postgres.engine.begin() as conn:
        # Minimal journaling: no free text, only a hash of the question for correlation.
        audit(
            conn,
            user.user_id,
            "QUERY",
            "assistant",
            None,
            {
                "intent": intent,
                "blocked": bool(state.get("is_blocked")),
                "question_sha256": hashlib.sha256(question.encode()).hexdigest()[:16],
                "images": len(imgs),
                "evidence": len(state.get("retrieved_evidence", [])),
                "generation_failed": bool(state.get("generation_failed")),
                "model_providers": providers,
                "cancelled": cancelled,
                "duration_ms": round(elapsed * 1000),
                "stages_ms": {k: round(v) for k, v in stages.items()},
            },
        )
    return state


def ask_streaming(
    svc: Services,
    user: Principal,
    question: str,
    equipment_id: str = "",
    images: list[bytes] | None = None,
    document_ids: list[str] | None = None,
    cancel: threading.Event | None = None,
) -> Iterator[tuple[str, Any]]:
    """Run `ask` and yield its answer as the model writes it.

    Yields ("stage", label) as each workflow step starts (safety check, search, writing,
    citation check), ("draft", "") when a generation starts (a citation repair starts a new draft),
    ("token", text) for each piece of text, then ("final", state) once the workflow is done.
    Drafts are UNVERIFIED: front-ends must label them so and replace them with the final
    state's response, the only answer whose citations were checked. Exceptions raised by
    `ask` (e.g. AuthError) are re-raised here.

    Setting `cancel` stops the workflow at its next step or model token; the final state then
    has ``cancelled`` set, and the query is still journaled and counted. The workflow runs in
    its own thread: a consumer that stops early sets `cancel` (on close) so that the model is
    not kept busy for nobody.
    """
    events: queue.Queue[tuple[str, Any]] = queue.Queue()
    stop = cancel or threading.Event()

    def sink(kind: str, text: str) -> None:
        events.put((kind, text))

    def worker() -> None:
        token = TOKEN_SINK.set(sink)
        cancel_token = QUERY_CANCEL.set(stop)
        try:
            events.put(("final", ask(svc, user, question, equipment_id, images, document_ids)))
        # Everything is forwarded to the consuming thread, which re-raises it there.
        except BaseException as exc:  # noqa: BLE001
            events.put(("error", exc))
        finally:
            QUERY_CANCEL.reset(cancel_token)
            TOKEN_SINK.reset(token)

    threading.Thread(target=worker, name="ask-stream", daemon=True).start()
    try:
        while True:
            kind, payload = events.get()
            if kind == "error":
                raise payload
            yield kind, payload
            if kind == "final":
                return
    finally:
        stop.set()  # no-op once the workflow is done; stops it if the consumer left early
