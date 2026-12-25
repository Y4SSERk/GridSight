"""Bounded LangGraph workflow: guards, intent routing, retrieval, MCP tools, generation, citations.

Graph (every loop is bounded by BudgetTracker and a wall-clock deadline):

    guard ──blocked──► END
      │
    router ──clarify──► clarify ─► END
      │ ──ticket────► ticket_draft ─► END
      │ ──tickets───► open_tickets ─► END   (registry listing, no model call)
      │ ──history───► mcp ─► generate
      │ ──documents─► retrieve ─(no evidence, 1 retry)─► broaden ─► retrieve
      │                  └──► generate ─► verify ─(invalid citations & budget left)─► generate
      └───────────────────────────────────────────────────────────────────────► END
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Literal, TypedDict, cast
from uuid import UUID  # noqa: TC003 - LangGraph resolves state type hints at runtime

from langgraph.graph import END, StateGraph
from langsmith import traceable

from gridsight.config import Settings, get_settings
from gridsight.domain.models import (
    EmbeddingModelMismatchError,
    RetrievedElement,
)
from gridsight.inference import (
    QUERY_DEADLINE,
    ModelBusyError,
    QueryCancelledError,
    raise_if_cancelled,
)
from gridsight.mcp.server import MaintenanceMCPService
from gridsight.observability import timed
from gridsight.orchestration.guards import check_deterministic_safety_guards
from gridsight.orchestration.model_client import (
    TOKEN_SINK,
    BudgetTracker,
    ModelClient,
    get_model_client,
)
from gridsight.orchestration.prompts import (
    CLARIFY_MESSAGE,
    DEADLINE_MESSAGE,
    HISTORY_NEEDS_EQUIPMENT_MESSAGE,
    IMAGE_ONLY_QUESTION,
    MAX_HISTORY_IN_PROMPT,
    MISCONFIGURED_MESSAGE,
    MODEL_UNAVAILABLE_MESSAGE,
    NO_EVIDENCE_MESSAGE,
    NO_HISTORY_MESSAGE,
    OVERLOADED_MESSAGE,
    open_tickets_message,
    repair_note,
    system_prompt,
)
from gridsight.retrieval.citation import (
    EVIDENCE_ECHO_STOPS,
    CitationReport,
    clean_model_answer,
    expand_numbered_citations,
    with_unresolved_references,
)
from gridsight.retrieval.service import RetrievalScope, RetrievalService
from gridsight.security.approval import ApprovalManager
from gridsight.storage.postgres import extract_technical_identifiers
from gridsight.text_utils import content_terms, strip_accents
from gridsight.tracing import Tracer

logger = logging.getLogger(__name__)

Intent = Literal["clarify", "ticket_draft", "open_tickets", "mcp_history", "document_retrieval"]

_TICKET_PATTERN = re.compile(
    r"\b(create|open|raise|file|log|submit)\s+(an?\s+|the\s+)?(new\s+)?ticket\b|"
    r"\bnew ticket\b",
    re.IGNORECASE,
)
# A listing of the registry ("open tickets on INV-02", "which tickets are still open?").
# Plural on purpose: "open ticket" alone reads as a request to create one.
_OPEN_TICKETS_PATTERN = re.compile(
    r"\b(open|pending|outstanding|active|current|unresolved)\s+(maintenance\s+)?tickets\b|"
    r"\btickets\s+(are\s+|still\s+|that\s+are\s+)*(open|pending|unresolved)\b",
    re.IGNORECASE,
)
_HISTORY_KEYWORDS = (
    # Not a bare "history": that route skips the documents ("history of PID research").
    "maintenance history",
    "intervention history",
    "incident history",
    "ticket history",
    "equipment history",
    "past interventions",
    "past incidents",
    "previous interventions",
    "previous incidents",
)
MAX_RETRIEVAL_ATTEMPTS = 2
MAX_CITATION_REPAIRS = 1


class AssistantState(TypedDict, total=False):
    """Bounded state schema for the GridSight maintenance assistant workflow."""

    query: str
    search_query: str
    images: list[bytes]
    user_id: UUID
    access_groups: list[str]
    equipment_id: str
    equipment_permissions: list[str]
    document_ids: list[str] | None
    intent: Intent
    clarify_reason: str  # what a clarification asks for ("equipment"), "" when generic
    scope: RetrievalScope | None
    retrieval_attempts: int
    citation_repairs: int
    deadline: float
    retrieved_evidence: list[RetrievedElement]
    mcp_history: list[dict[str, Any]]
    is_blocked: bool
    refusal_reason: str
    pending_approval: dict[str, Any] | None
    final_response: str
    citation_report: CitationReport | None
    unresolved_citations: list[str]
    generation_failed: bool
    overloaded: bool
    misconfigured: bool
    cancelled: bool
    error_detail: str
    budget_tracker: BudgetTracker


_ABSTENTION_MARKERS = (
    "insufficient",
    "no evidence",
    "not enough evidence",
    "none of the supplied evidence",
    "none of the provided evidence",
)


def is_abstention(answer: str) -> bool:
    """True when the answer explicitly declines for lack of evidence (needs no citation)."""
    text = strip_accents(answer.lower())
    return any(marker in text for marker in _ABSTENTION_MARKERS)


def evidence_to_show(state: AssistantState) -> list[RetrievedElement]:
    """The passages to list as sources: none under a refusal, which rests on none of them.

    With a photo they stay: the figures that look like it are useful without an answer.
    """
    if is_abstention(state.get("final_response", "")) and not state.get("images"):
        report = state.get("citation_report")
        if report is None or not report.has_citations:
            return []
    return state.get("retrieved_evidence", [])


def classify_intent(query: str, has_images: bool) -> Intent:
    """Deterministic, auditable intent classification (no LLM call)."""
    q = query.strip()
    if _OPEN_TICKETS_PATTERN.search(q):
        return "open_tickets"
    if _TICKET_PATTERN.search(q):
        return "ticket_draft"
    if any(kw in q.lower() for kw in _HISTORY_KEYWORDS):
        return "mcp_history"
    if not has_images and not extract_technical_identifiers(q) and len(content_terms(q)) < 2:
        return "clarify"
    return "document_retrieval"


@traceable(
    run_type="llm",
    name="model_generate",
    # The client object is not data: trace the prompt only.
    process_inputs=lambda inputs: {k: v for k, v in inputs.items() if k != "client"},
)
def _generate(
    client: ModelClient,
    messages: list[dict[str, str]],
    *,
    system_prompt: str,
    timeout: float,
    stop: list[str],
) -> str:
    """One model call, recorded as an LLM run when LangSmith tracing is on (no-op otherwise)."""
    with timed("generate"):
        return client.generate(messages, system_prompt=system_prompt, timeout=timeout, stop=stop)


class WorkflowOrchestrator:
    """Coordinates the LangGraph state machine, injecting services and budget controls."""

    def __init__(
        self,
        settings: Settings | None = None,
        retrieval_service: RetrievalService | None = None,
        mcp_service: MaintenanceMCPService | None = None,
        approval_manager: ApprovalManager | None = None,
        model_client: ModelClient | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.tracer = tracer or Tracer(self.settings)
        self.retrieval = retrieval_service or RetrievalService(settings=self.settings)
        self.approval = approval_manager or ApprovalManager(settings=self.settings)
        self.mcp = mcp_service or MaintenanceMCPService(
            settings=self.settings, approval_manager=self.approval
        )
        self.model_client = model_client or get_model_client(settings=self.settings)
        self.graph = self._build_graph()

    def _build_graph(self) -> Any:
        builder = StateGraph(cast("type[Any]", AssistantState))
        builder.add_node("guard", self._guard_node)
        builder.add_node("router", self._router_node)
        builder.add_node("clarify", self._clarify_node)
        builder.add_node("ticket_draft", self._ticket_draft_node)
        builder.add_node("open_tickets", self._open_tickets_node)
        builder.add_node("mcp", self._mcp_node)
        builder.add_node("retrieve", self._retrieval_node)
        builder.add_node("broaden", self._broaden_node)
        builder.add_node("generate", self._generation_node)
        builder.add_node("verify", self._verify_node)

        builder.set_entry_point("guard")
        builder.add_conditional_edges(
            "guard", lambda s: "blocked" if s.get("is_blocked") else "ok",
            {"blocked": END, "ok": "router"},
        )  # fmt: skip
        builder.add_conditional_edges(
            "router",
            lambda s: s["intent"],
            {
                "clarify": "clarify",
                "ticket_draft": "ticket_draft",
                "open_tickets": "open_tickets",
                "mcp_history": "mcp",
                "document_retrieval": "retrieve",
            },
        )
        builder.add_conditional_edges(
            "retrieve", self._after_retrieval, {"retry": "broaden", "generate": "generate"}
        )
        builder.add_edge("broaden", "retrieve")
        builder.add_edge("mcp", "generate")
        builder.add_conditional_edges(
            "generate",
            lambda s: "failed" if s.get("generation_failed") else "verify",
            {"failed": END, "verify": "verify"},
        )
        builder.add_conditional_edges(
            "verify", self._after_verify, {"repair": "generate", "done": END}
        )
        builder.add_edge("clarify", END)
        builder.add_edge("ticket_draft", END)
        builder.add_edge("open_tickets", END)
        return builder.compile()

    # ---- helpers

    @staticmethod
    def _stage(label: str) -> None:
        """Tell a streaming caller what the workflow is doing now (no-op when not streaming).

        Every step starts here, so it is also where a stopped request ends (between steps)."""
        raise_if_cancelled()
        sink = TOKEN_SINK.get()
        if sink is not None:
            sink("stage", label)

    @staticmethod
    def _remaining(state: AssistantState) -> float:
        return state.get("deadline", time.monotonic() + 60) - time.monotonic()

    def _scope(self, state: AssistantState) -> RetrievalScope:
        scope = state.get("scope")
        if scope is None:
            scope = self.retrieval.resolve_scope(
                state.get("access_groups", []), state.get("document_ids")
            )
        return scope

    # ---- nodes

    def _guard_node(self, state: AssistantState) -> dict[str, Any]:
        """Deterministic safety rules, evaluated before any model or retrieval call."""
        self._stage("Checking the request against the safety rules")
        guard = check_deterministic_safety_guards(state.get("query", ""))
        if guard.is_blocked:
            return {
                "is_blocked": True,
                "refusal_reason": guard.reason,
                "final_response": guard.refusal_message,
            }
        return {"is_blocked": False}

    def _router_node(self, state: AssistantState) -> dict[str, Any]:
        """Classify intent once and record it in state (auditable routing decision)."""
        self._stage("Working out what you are asking")
        intent = classify_intent(state.get("query", ""), bool(state.get("images")))
        if intent in ("mcp_history", "open_tickets") and not state.get("equipment_id"):
            # History and tickets are kept per equipment: ask which one instead of guessing.
            return {
                "intent": "clarify",
                "clarify_reason": "equipment",
                "final_response": HISTORY_NEEDS_EQUIPMENT_MESSAGE,
            }
        return {"intent": intent}

    def _clarify_node(self, state: AssistantState) -> dict[str, Any]:
        """Ask for what is missing (the router may already have said what that is)."""
        return {
            "final_response": state.get("final_response") or CLARIFY_MESSAGE,
            "retrieved_evidence": [],
        }

    def _retrieval_node(self, state: AssistantState) -> dict[str, Any]:
        """Hybrid multimodal retrieval over the caller's scope (resolved once, then reused)."""
        if self._remaining(state) <= 0:
            return {"retrieved_evidence": [], "retrieval_attempts": MAX_RETRIEVAL_ATTEMPTS}
        scope = self._scope(state)
        if state.get("retrieval_attempts", 0):
            self._stage("Searching again with the key terms only")
        else:
            manuals = len(scope.revision_ids)
            photo = " and comparing your photo with the figures" if state.get("images") else ""
            self._stage(f"Searching {manuals} manual{'s' if manuals != 1 else ''}{photo}")
        evidence = self.retrieval.search_hybrid(
            query=state.get("search_query") or state.get("query", ""),
            access_groups=state.get("access_groups", []),
            limit_per_channel=5,
            top_k_rerank=5,
            include_visual=True,
            query_images=state.get("images") or None,
            scope=scope,
            # A broadened retry finds candidates with key terms only; relevance is still
            # judged against the question actually asked.
            judge_query=state.get("query") or None,
        )
        return {
            "scope": scope,
            "retrieved_evidence": evidence,
            "retrieval_attempts": state.get("retrieval_attempts", 0) + 1,
        }

    def _after_retrieval(self, state: AssistantState) -> str:
        if (
            not state.get("retrieved_evidence")
            and state.get("retrieval_attempts", 0) < MAX_RETRIEVAL_ATTEMPTS
            and self._remaining(state) > 5
        ):
            return "retry"
        return "generate"

    def _broaden_node(self, state: AssistantState) -> dict[str, Any]:
        """Deterministic query relaxation: keep only technical codes and content terms."""
        self._stage("No passage matched: relaxing the search")
        query = state.get("query", "")
        parts = extract_technical_identifiers(query) + sorted(content_terms(query))
        broadened = " ".join(parts)
        if not broadened or broadened == query:
            # Nothing to relax: skip straight to generation on the next pass.
            return {"retrieval_attempts": MAX_RETRIEVAL_ATTEMPTS}
        return {"search_query": broadened}

    def _mcp_node(self, state: AssistantState) -> dict[str, Any]:
        """Maintenance history via the MCP tool, plus supporting manual evidence."""
        eq_id = state.get("equipment_id", "")
        if self._remaining(state) <= 0:
            return {"retrieved_evidence": [], "mcp_history": []}
        self._stage(f"Reading the maintenance history of {eq_id}")
        scope = self._scope(state)
        evidence = self.retrieval.search_hybrid(
            query=state.get("query", ""),
            access_groups=state.get("access_groups", []),
            limit_per_channel=3,
            top_k_rerank=2,
            scope=scope,
        )
        return {
            "scope": scope,
            "mcp_history": self.mcp.get_equipment_history(eq_id),
            "retrieved_evidence": evidence,
        }

    def _open_tickets_node(self, state: AssistantState) -> dict[str, Any]:
        """List the equipment's open tickets straight from the registry (MCP tool, no model)."""
        eq_id = state.get("equipment_id", "")
        self._stage(f"Reading the open tickets of {eq_id}")
        tickets = self.mcp.get_open_tickets(eq_id)
        return {"retrieved_evidence": [], "final_response": open_tickets_message(eq_id, tickets)}

    def _ticket_draft_node(self, state: AssistantState) -> dict[str, Any]:
        """Propose a ticket and issue a single-use approval token; nothing is created yet."""
        self._stage("Drafting a ticket for your approval")
        query = state.get("query", "")
        eq_id = state.get("equipment_id", "")
        if "user_id" not in state or not eq_id:
            return {
                "pending_approval": None,
                "final_response": "Cannot create a ticket: an authenticated user and an "
                "equipment are required.",
            }
        if "ticket_create" not in state.get("equipment_permissions", []):
            return {
                "pending_approval": None,
                "final_response": f"You are not allowed to create a ticket on {eq_id}.",
            }
        title = f"Intervention required on {eq_id}"
        description = f"Ticket opened following the request: {query.strip()}"

        approval_id, token = self.approval.create_approval_request(
            user_id=state["user_id"],
            equipment_id=eq_id,
            action="create_ticket",
            title=title,
            description=description,
            ttl_seconds=300,
        )
        proposal_msg = (
            "MAINTENANCE TICKET PROPOSAL:\n"
            f"- Equipment: {eq_id}\n"
            f"- Title: {title}\n"
            f"- Description: {description}\n"
            "- Approval validity: 5 minutes, single use\n\n"
            "No ticket has been created. Confirm explicitly to create it."
        )
        return {
            "pending_approval": {
                "approval_id": str(approval_id),
                "token": token,
                "title": title,
                "description": description,
                "equipment_id": eq_id,
            },
            "final_response": proposal_msg,
        }

    def _generation_node(self, state: AssistantState) -> dict[str, Any]:
        """Assemble untrusted context, call the model (budgeted, deadline-bound)."""
        tracker = state.get("budget_tracker") or BudgetTracker(
            max_calls=self.settings.max_model_calls
        )
        remaining = self._remaining(state)
        if remaining <= 1:
            return {"final_response": DEADLINE_MESSAGE}

        evidence = state.get("retrieved_evidence", [])
        history = state.get("mcp_history", [])
        if not evidence and not history:
            # Nothing to ground an answer on: never let the model answer from its own knowledge.
            if state.get("intent") == "mcp_history":
                self._stage("No intervention is recorded")
                empty = NO_HISTORY_MESSAGE.format(equipment=state.get("equipment_id", ""))
                return {"final_response": empty, "budget_tracker": tracker}
            self._stage("No passage of the manuals answers this")
            return {"final_response": NO_EVIDENCE_MESSAGE, "budget_tracker": tracker}
        tracker.increment()
        if state.get("citation_report") is not None:
            self._stage("Rewriting the answer: some citations did not check out")
        else:
            pages = sorted({e.page_number for e in evidence})
            where = f" (p. {', '.join(map(str, pages[:6]))})" if pages else ""
            source = f"{len(evidence)} passage{'s' if len(evidence) != 1 else ''}{where}"
            if history:
                source += f" and {len(history)} past intervention{'s' if len(history) != 1 else ''}"
            self._stage(f"Writing the answer from {source}")

        repair = repair_note(state.get("citation_report"))
        prompt = system_prompt(
            self.retrieval.format_context(evidence, state.get("scope")),
            history,
            has_images=bool(state.get("images")),
            repair=repair,
        )
        user_prompt = state.get("query", "").strip() or IMAGE_ONLY_QUESTION
        try:
            response_text = _generate(
                self.model_client,
                [{"role": "user", "content": user_prompt}],
                system_prompt=prompt,
                timeout=remaining,
                stop=EVIDENCE_ECHO_STOPS,
            )
        except RuntimeError:
            # Model unreachable or deadline exceeded: degrade gracefully, never invent content.
            logger.exception("Model generation failed")
            return {
                "final_response": MODEL_UNAVAILABLE_MESSAGE,
                "budget_tracker": tracker,
                "generation_failed": True,
            }
        # Strip echoed prompt scaffolding and invented [HIST] tags, then expand the model's
        # evidence numbers into canonical citations before verification.
        response_text = clean_model_answer(
            response_text,
            {str(h["citation"]) for h in history[:MAX_HISTORY_IN_PROMPT] if h.get("citation")},
        )
        response_text, unresolved = expand_numbered_citations(
            response_text, evidence, self.retrieval.revision_labels(evidence, state.get("scope"))
        )
        result: dict[str, Any] = {
            "final_response": response_text,
            "unresolved_citations": unresolved,
            "budget_tracker": tracker,
        }
        if repair:
            result["citation_repairs"] = state.get("citation_repairs", 0) + 1
        return result

    def _verify_node(self, state: AssistantState) -> dict[str, Any]:
        self._stage("Checking every citation against the manuals")
        with timed("verify"):
            report = self.retrieval.verify_citations(
                state.get("final_response", ""), scope=state.get("scope")
            )
        report = with_unresolved_references(report, state.get("unresolved_citations", []))
        return {"citation_report": report}

    def _after_verify(self, state: AssistantState) -> str:
        report = state.get("citation_report")
        tracker = state.get("budget_tracker")
        needs_repair = report is not None and (
            (report.has_citations and not report.is_valid)
            # An answer built on evidence but citing none cannot be verified at all.
            or (not report.has_citations and not is_abstention(state.get("final_response", "")))
        )
        if (
            needs_repair
            and state.get("retrieved_evidence")
            and state.get("citation_repairs", 0) < MAX_CITATION_REPAIRS
            and tracker is not None
            and tracker.remaining > 0
            and self._remaining(state) > 5
        ):
            return "repair"
        return "done"

    # ---- entry point

    def run(
        self,
        query: str = "",
        user_id: UUID | None = None,
        access_groups: list[str] | None = None,
        equipment_id: str = "",
        images: list[bytes] | None = None,
        document_ids: list[str] | None = None,
        equipment_permissions: list[str] | None = None,
    ) -> AssistantState:
        """Execute the workflow for an authenticated user request.

        `user_id`, `access_groups` and `equipment_permissions` (the caller's permissions on
        `equipment_id`) must come from the authenticated session (API layer);
        with no access groups the retrieval fails closed and returns no evidence.
        """
        initial_state: AssistantState = {
            "query": query,
            "images": [img for img in (images or []) if img],
            "access_groups": access_groups or [],
            "equipment_id": equipment_id,
            "equipment_permissions": equipment_permissions or [],
            "document_ids": document_ids,
            "retrieval_attempts": 0,
            "citation_repairs": 0,
            "deadline": time.monotonic() + self.settings.query_timeout_seconds,
            "budget_tracker": BudgetTracker(max_calls=self.settings.max_model_calls),
        }
        if user_id is not None:
            initial_state["user_id"] = user_id
        token = QUERY_DEADLINE.set(initial_state["deadline"])
        trace_scope = self.tracer.scope(
            equipment_id=equipment_id, images=len(initial_state["images"])
        )
        try:
            with trace_scope:
                final_state: AssistantState = self.graph.invoke(
                    initial_state, config={"run_name": "gridsight_question"}
                )
        except ModelBusyError:
            # Models stayed busy until this request's deadline: fail fast, never hang.
            logger.warning("Models busy until deadline; request shed")
            return {**initial_state, "overloaded": True, "final_response": OVERLOADED_MESSAGE}
        except QueryCancelledError:
            # The user stopped it: end now, without an answer (the caller records it).
            logger.info("Query stopped by the user")
            return {**initial_state, "cancelled": True, "final_response": ""}
        except EmbeddingModelMismatchError as exc:
            # Deployment error (index embedded by other models): refuse clearly.
            logger.error("Embedding model mismatch: %s", exc)
            return {
                **initial_state,
                "misconfigured": True,
                "error_detail": str(exc),
                "final_response": MISCONFIGURED_MESSAGE,
            }
        finally:
            QUERY_DEADLINE.reset(token)
        return final_state
