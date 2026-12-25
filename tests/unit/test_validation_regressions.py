"""Regression tests for multi-line bullet citation checks and insufficient-evidence abstention."""

from __future__ import annotations

from unittest.mock import MagicMock
from uuid import UUID, uuid4

from gridsight.domain.models import ElementType, MatchType, RetrievedElement
from gridsight.retrieval.citation import CitationVerifier
from gridsight.retrieval.service import RetrievalService
from tests.doubles import LexicalReranker


def _rows(rows: list[dict]) -> list[dict]:
    """DB rows as returned by PostgresStorageAdapter.get_elements_by_ids (with doc/revision)."""
    return [{"document_id": "PV-DOC-001", "revision": "1.1", **r} for r in rows]


def _make_el(
    element_id: str,
    content_text: str,
    *,
    match_type: MatchType = MatchType.DENSE_TEXT,
    element_type: ElementType = ElementType.TEXT_PARA,
    page_number: int = 5,
    minio_asset_key: str | None = None,
) -> RetrievedElement:
    return RetrievedElement(
        element_id=element_id,
        revision_id=UUID("410a4548-111a-40b0-abaa-377d3eceb0e2"),
        document_id="PV-DOC-001",
        page_number=page_number,
        content_text=content_text,
        element_type=element_type,
        score=0.75,
        match_type=match_type,
        content_hash_sha256=f"hash-{element_id}",
        minio_asset_key=minio_asset_key,
    )


def test_citation_verifier_evaluates_markdown_bullets_independently() -> None:
    """Multiple Markdown bullets with distinct citations and codes do not cross-contaminate."""
    mock_pg = MagicMock()
    mock_pg.get_active_revision.return_value = {"id": uuid4(), "revision": "1.1"}
    verifier = CitationVerifier(postgres=mock_pg)
    mock_pg.get_elements_by_ids = MagicMock(
        return_value=_rows(
            [
                {
                    "element_id": "P05-TAB01-R01",
                    "page_number": 5,
                    "content_text": "Code: AL-01 | Check DIAG-DC-01 and FIG-02.",
                    "structured_data": {},
                },
                {
                    "element_id": "P07-TAB01-R02",
                    "page_number": 7,
                    "content_text": "Ticket: INC-117 | String fuse B03 blown.",
                    "structured_data": {},
                },
            ]
        )
    )
    mock_pg.get_active_revisions.return_value = {
        uuid4(): {"document_id": "PV-DOC-001", "revision": "1.1"}
    }

    grounded_bullets = (
        "**Retrieved Technical Findings:**\n"
        "- **[table_row]** Code AL-01 requires checking DIAG-DC-01 and FIG-02 "
        "[DOC: PV-DOC-001 REV: 1.1 PAGE: 5 ELEM: P05-TAB01-R01]\n"
        "- **[table_row]** Ticket INC-117 documents string fuse B03 blown "
        "[DOC: PV-DOC-001 REV: 1.1 PAGE: 7 ELEM: P07-TAB01-R02]"
    )
    report = verifier.verify_citations(grounded_bullets)
    assert report.is_valid is True
    assert report.claims_grounded is True
    assert report.verification_status == "citations_verified"
    assert report.unsupported_claims == []

    # An ungrounded code in bullet 2 is still caught against bullet 2's citation only
    ungrounded_bullets = (
        "**Retrieved Technical Findings:**\n"
        "- **[table_row]** Code AL-01 requires checking DIAG-DC-01 "
        "[DOC: PV-DOC-001 REV: 1.1 PAGE: 5 ELEM: P05-TAB01-R01]\n"
        "- **[table_row]** Alert AL-99 on string fuse B03 "
        "[DOC: PV-DOC-001 REV: 1.1 PAGE: 7 ELEM: P07-TAB01-R02]"
    )
    bad_report = verifier.verify_citations(ungrounded_bullets)
    assert bad_report.is_valid is False
    assert bad_report.verification_status == "ungrounded_claims"
    assert len(bad_report.unsupported_claims) == 1
    assert bad_report.unsupported_claims[0]["code"] == "AL-99"


def test_search_hybrid_abstains_on_unrelated_dense_only_results() -> None:
    """Unrelated dense nearest neighbors with zero lexical/exact/term overlap return []."""
    pg = MagicMock()
    rev_id = UUID("410a4548-111a-40b0-abaa-377d3eceb0e2")
    pg.get_active_revisions.return_value = {
        rev_id: {"document_id": "PV-DOC-001", "revision": "1.1", "embedding_model": "test|models"}
    }
    pg.search_lexical.return_value = []
    pg.search_exact_identifiers.return_value = []
    pg.revalidate_elements.side_effect = lambda candidates, *_a, **_k: candidates

    qdrant = MagicMock()
    qdrant.search_text.return_value = [
        _make_el("P06-PARA-02", "Standard non-intrusive procedure PROC-PV-01.", page_number=6)
    ]
    qdrant.search_visual.return_value = []

    embedder = MagicMock()
    embedder.model_id = "test|models"
    embedder.embed_text.return_value = [[0.1] * 1024]
    embedder.embed_text_for_visual.return_value = [[0.1] * 1024]

    svc = RetrievalService(
        postgres=pg,
        qdrant=qdrant,
        embedder=embedder,
        reranker=LexicalReranker(),
        citation_verifier=MagicMock(),
    )

    res = svc.search_hybrid(
        query="How do I calibrate a quantum flux capacitor on Mars?",
        access_groups=["technicians"],
        include_visual=True,
    )
    assert res == []


def test_search_hybrid_preserves_image_only_and_combined_queries_without_lexical_overlap() -> None:
    """Image-only and combined text+image queries preserve visual results without lexical overlap."""
    pg = MagicMock()
    rev_id = UUID("410a4548-111a-40b0-abaa-377d3eceb0e2")
    pg.get_active_revisions.return_value = {
        rev_id: {"document_id": "PV-DOC-001", "revision": "1.1", "embedding_model": "test|models"}
    }
    pg.search_lexical.return_value = []
    pg.search_exact_identifiers.return_value = []
    pg.revalidate_elements.side_effect = lambda candidates, *_a, **_k: candidates

    fig = _make_el(
        "FIG-04",
        "Figure FIG-04: PV-SITE 01 diagnostic diagram",
        match_type=MatchType.VISUAL,
        element_type=ElementType.FIGURE,
        minio_asset_key="figures/PV-DOC-001/1.1/FIG-04.png",
    )
    qdrant = MagicMock()
    qdrant.search_text.return_value = [
        _make_el("P03-PARA-01", "Inverter INV-02 string DC wiring overview.", page_number=3)
    ]
    qdrant.search_visual.return_value = [fig]

    embedder = MagicMock()
    embedder.model_id = "test|models"
    embedder.embed_text.return_value = [[0.1] * 1024]
    embedder.embed_text_for_visual.return_value = [[0.1] * 1024]
    embedder.embed_image.return_value = [[0.2] * 1024]

    svc = RetrievalService(
        postgres=pg,
        qdrant=qdrant,
        embedder=embedder,
        reranker=LexicalReranker(),
        citation_verifier=MagicMock(),
    )

    img_only = svc.search_hybrid(
        query="",
        access_groups=["technicians"],
        query_images=[b"fake-png-bytes"],
    )
    assert [el.element_id for el in img_only] == ["FIG-04"]

    combined = svc.search_hybrid(
        query="Check inverter INV-02 wiring",
        access_groups=["technicians"],
        include_visual=True,
        query_images=[b"fake-png-bytes"],
    )
    ids = {el.element_id for el in combined}
    assert "FIG-04" in ids
    assert "P03-PARA-01" in ids
    # The closest figure leads whatever the text ranking says, and the model is told what it is.
    assert [(el.element_id, el.photo_match) for el in combined] == [
        ("FIG-04", True),
        ("P03-PARA-01", False),
    ]
    assert svc.format_context(combined).count("PHOTO_MATCH:") == 1

    # One photo gets three different leads (a caption repeated in a row counts once); three
    # photos get one each.
    def figure(n: int, caption: str) -> RetrievedElement:
        return fig.model_copy(
            update={"element_id": f"FIG-{n}", "content_text": f"Figure FIG-{n}: {caption}"}
        )

    qdrant.search_visual.return_value = [
        figure(1, "PID"), figure(2, "PID"), figure(3, "Hot spot"), figure(5, "Soiling"),
        figure(6, "Corrosion"),
    ]  # fmt: skip
    found = svc.search_hybrid(
        "", access_groups=["technicians"], query_images=[b"a"], top_k_rerank=5
    )
    assert [el.element_id for el in found if el.photo_match] == ["FIG-1", "FIG-3", "FIG-5"]
    assert len(found) == 5
    embedder.embed_image.return_value = [[0.2] * 1024] * 3
    found = svc.search_hybrid("", access_groups=["technicians"], query_images=[b"a", b"b", b"c"])
    assert [el.element_id for el in found if el.photo_match] == ["FIG-1"]


class _CalibratedReranker:
    """Cross-encoder double returning fixed relevance probabilities."""

    calibrated = True

    def __init__(self, score: float) -> None:
        self.score = score

    def rerank(
        self, query: str, candidates: list[RetrievedElement], top_k: int = 3
    ) -> list[RetrievedElement]:
        return [c.model_copy(update={"score": self.score}) for c in candidates[:top_k]]


def _floor_service(score: float, floor: float, *, calibrated: bool = True) -> RetrievalService:
    from gridsight.config import Settings

    pg = MagicMock()
    rev_id = UUID("410a4548-111a-40b0-abaa-377d3eceb0e2")
    pg.get_active_revisions.return_value = {
        rev_id: {"document_id": "PV-DOC-001", "revision": "1.1", "embedding_model": "test|models"}
    }
    # A bibliography line sharing the query's words passes the term-overlap check.
    hit = _make_el("P99-PARA-01", "Conference on solar research, Sydney, Australia, capital costs")
    pg.search_lexical.return_value = [hit]
    pg.search_exact_identifiers.return_value = []
    pg.revalidate_elements.side_effect = lambda candidates, *_a, **_k: candidates
    qdrant = MagicMock()
    qdrant.search_text.return_value = [hit]
    embedder = MagicMock()
    embedder.model_id = "test|models"
    embedder.embed_text.return_value = [[0.1] * 1024]
    reranker = _CalibratedReranker(score)
    if not calibrated:
        reranker.calibrated = False  # type: ignore[misc]
    return RetrievalService(
        settings=Settings(retrieval_min_relevance=floor),
        postgres=pg,
        qdrant=qdrant,
        embedder=embedder,
        reranker=reranker,
        citation_verifier=MagicMock(),
    )


def test_search_hybrid_abstains_below_the_relevance_floor() -> None:
    """Term overlap is not enough: a calibrated reranker judging every passage irrelevant wins."""
    query = "What is the capital of Australia?"
    assert _floor_service(0.05, 0.3).search_hybrid(query=query, access_groups=["t"]) == []
    kept = _floor_service(0.6, 0.3).search_hybrid(query=query, access_groups=["t"])
    assert [e.element_id for e in kept] == ["P99-PARA-01"]


def test_relevance_floor_is_off_at_zero_and_for_uncalibrated_rerankers() -> None:
    query = "What is the capital of Australia?"
    assert _floor_service(0.05, 0.0).search_hybrid(query=query, access_groups=["t"])
    uncalibrated = _floor_service(0.05, 0.3, calibrated=False)
    assert uncalibrated.search_hybrid(query=query, access_groups=["t"])


class _QueryScoredReranker(_CalibratedReranker):
    """Scores by the query it is given: the keyword-only retry looks relevant, the question not."""

    def __init__(self) -> None:
        super().__init__(0.0)
        self.queries: list[str] = []

    def rerank(
        self, query: str, candidates: list[RetrievedElement], top_k: int = 3
    ) -> list[RetrievedElement]:
        self.queries.append(query)
        self.score = 0.6 if query == "australia capital" else 0.02
        return super().rerank(query, candidates, top_k)


def test_broadened_retry_is_judged_against_the_question_asked() -> None:
    """A-03: "australia capital" matches a bibliography line; the question asked does not."""
    svc = _floor_service(0.0, 0.1)
    reranker = _QueryScoredReranker()
    svc.reranker = reranker
    question = "What is the capital of Australia?"
    # Judged on the keywords alone, the off-topic passage would pass the floor ...
    assert svc.search_hybrid(query="australia capital", access_groups=["t"])
    # ... judged on the question, it does not: the workflow abstains.
    assert (
        svc.search_hybrid(query="australia capital", access_groups=["t"], judge_query=question)
        == []
    )
    assert reranker.queries[-1] == question


def test_workflow_retry_passes_the_original_question_as_judge() -> None:
    from gridsight.config import Settings
    from gridsight.orchestration.graph import WorkflowOrchestrator

    retrieval = MagicMock()
    retrieval.search_hybrid.return_value = []
    orch = WorkflowOrchestrator(Settings(), retrieval_service=retrieval, mcp_service=MagicMock())
    orch._scope = MagicMock(return_value=MagicMock(revision_ids=[1]))  # type: ignore[method-assign]
    state = {"query": "What is the capital of Australia?", "search_query": "australia capital",
             "access_groups": ["t"], "retrieval_attempts": 1}  # fmt: skip
    orch._retrieval_node(state)  # type: ignore[arg-type]
    kwargs = retrieval.search_hybrid.call_args.kwargs
    assert kwargs["query"] == "australia capital"
    assert kwargs["judge_query"] == "What is the capital of Australia?"
