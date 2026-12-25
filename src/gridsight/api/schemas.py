"""Request and response models of the HTTP API, and the mapping from workflow state to them."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from gridsight.orchestration.graph import evidence_to_show

if TYPE_CHECKING:
    from gridsight.orchestration.graph import AssistantState
    from gridsight.retrieval.citation import CitationReport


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
    # Set when intent is "clarify": what is missing ("equipment"), "" for a vague question.
    clarify_reason: str = ""
    citation_report: CitationReportOut | None = None


class TranscriptOut(BaseModel):
    text: str
    language: str
    duration_seconds: float


class TicketProposal(BaseModel):
    equipment_id: str = Field(min_length=1, max_length=100)
    title: str = Field(min_length=3, max_length=500)
    description: str = Field(min_length=3, max_length=5000)


class TicketCreate(TicketProposal):
    approval_id: uuid.UUID
    approval_token: str = Field(min_length=20, max_length=200)


def query_response(state: AssistantState) -> QueryResponse:
    """The API's view of a finished workflow run."""
    report = state.get("citation_report")
    tracker = state.get("budget_tracker")
    return QueryResponse(
        intent=state.get("intent"),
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
            for e in evidence_to_show(state)
        ],
        citations_valid=report.is_valid if report else None,
        citation_status=report.verification_status if report else None,
        pending_approval=state.get("pending_approval"),
        model_calls=tracker.current_calls if tracker else 0,
        refusal_reason=str(state.get("refusal_reason") or ""),
        clarify_reason=str(state.get("clarify_reason") or ""),
        citation_report=citation_report_out(report) if report else None,
    )


def citation_report_out(report: CitationReport) -> CitationReportOut:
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
