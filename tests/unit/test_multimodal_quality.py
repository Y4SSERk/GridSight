"""Targeted tests for visual asset loading, retrieval quality, answer grounding, and citation status."""

from __future__ import annotations

from unittest.mock import MagicMock
from uuid import UUID, uuid4

from gridsight.domain.models import ElementType, MatchType, RetrievedElement
from gridsight.orchestration.graph import WorkflowOrchestrator
from gridsight.retrieval.citation import CitationVerifier
from gridsight.retrieval.fusion import reciprocal_rank_fusion
from gridsight.ui.common import load_visual_asset_bytes


def _rows(rows: list[dict]) -> list[dict]:
    """DB rows as returned by PostgresStorageAdapter.get_elements_by_ids (with doc/revision)."""
    return [{"document_id": "PV-DOC-001", "revision": "1.1", **r} for r in rows]


def _make_el(
    element_id: str,
    content_text: str,
    *,
    score: float = 0.5,
    match_type: MatchType = MatchType.FTS,
    element_type: ElementType = ElementType.TEXT_PARA,
    page_number: int = 2,
    content_hash: str | None = None,
    minio_asset_key: str | None = None,
) -> RetrievedElement:
    return RetrievedElement(
        element_id=element_id,
        revision_id=UUID("410a4548-111a-40b0-abaa-377d3eceb0e2"),
        document_id="PV-DOC-001",
        page_number=page_number,
        content_text=content_text,
        element_type=element_type,
        score=score,
        match_type=match_type,
        content_hash_sha256=content_hash or f"hash-{element_id}",
        minio_asset_key=minio_asset_key,
    )


def test_load_visual_asset_bytes_resolves_and_handles_missing_assets() -> None:
    """load_visual_asset_bytes fetches the figure through the API (which checks access)."""
    from gridsight.ui.api_client import ApiError

    api_ok = MagicMock()
    api_ok.asset_image.return_value = b"png-bytes"
    data, err = load_visual_asset_bytes(api_ok, "PV-DOC-001", "FIG-04")
    assert data == b"png-bytes"
    assert err is None
    api_ok.asset_image.assert_called_once_with("PV-DOC-001", "FIG-04")

    api_missing = MagicMock()
    api_missing.asset_image.side_effect = ApiError(404, "Asset not found")
    data_m, err_m = load_visual_asset_bytes(api_missing, "PV-DOC-001", "FIG-99")
    assert data_m is None
    assert err_m is not None and "Asset not found" in err_m


def test_rrf_deduplicates_identical_hashes_and_drops_empty_noise() -> None:
    """RRF skips empty non-visual chunks and deduplicates identical content hashes."""
    c1 = _make_el("P02-TXT-01", "Procedure PROC-PV-01 for AL-01", content_hash="same-hash")
    c2 = _make_el("P02-TXT-02", "Procedure PROC-PV-01 for AL-01", content_hash="same-hash")
    empty_noise = _make_el("P01-EMPTY", "   ", content_hash="empty-hash")
    fused = reciprocal_rank_fusion([[c1, empty_noise], [c2]], weights=[1.0, 1.0])
    assert [el.element_id for el in fused] == ["P02-TXT-01"]


def test_retrieval_node_requests_five_excerpts_for_completeness() -> None:
    """WorkflowOrchestrator._retrieval_node requests top_k_rerank=5 for excerpt completeness."""
    retrieval = MagicMock()
    retrieval.search_hybrid.return_value = []
    orch = WorkflowOrchestrator(
        retrieval_service=retrieval,
        mcp_service=MagicMock(),
        approval_manager=MagicMock(),
        model_client=MagicMock(),
    )
    orch._retrieval_node({"query": "AL-01", "access_groups": ["technicians"]})
    assert retrieval.search_hybrid.call_args.kwargs["top_k_rerank"] == 5


def test_citation_verifier_distinguishes_no_citations_vs_verified_vs_ungrounded() -> None:
    """CitationReport distinguishes no_citations, citations_verified, and ungrounded_claims."""
    mock_pg = MagicMock()
    mock_pg.get_active_revision.return_value = {"id": uuid4(), "revision": "1.1"}
    verifier = CitationVerifier(postgres=mock_pg)
    mock_pg.get_elements_by_ids = MagicMock(
        return_value=_rows(
            [
                {
                    "element_id": "P05-TAB01-R01",
                    "page_number": 5,
                    "content_text": "AL-01: FC link down.",
                    "structured_data": {},
                }
            ]
        )
    )
    mock_pg.get_active_revisions.return_value = {
        uuid4(): {"document_id": "PV-DOC-001", "revision": "1.1"}
    }

    rep_none = verifier.verify_citations("No citations in this answer.")
    assert rep_none.verification_status == "no_citations"
    assert rep_none.has_citations is False
    assert rep_none.claims_grounded is False

    rep_ok = verifier.verify_citations(
        "Alert AL-01 detected [DOC: PV-DOC-001 REV: 1.1 PAGE: 5 ELEM: P05-TAB01-R01]."
    )
    assert rep_ok.verification_status == "citations_verified"
    assert rep_ok.has_citations is True
    assert rep_ok.claims_grounded is True

    rep_bad_claim = verifier.verify_citations(
        "Alert AL-99 detected [DOC: PV-DOC-001 REV: 1.1 PAGE: 5 ELEM: P05-TAB01-R01]."
    )
    assert rep_bad_claim.verification_status == "ungrounded_claims"
    assert rep_bad_claim.claims_grounded is False
