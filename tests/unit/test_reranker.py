"""Unit tests for cross-encoder reranking services."""

from __future__ import annotations

from uuid import uuid4

from gridsight.domain.models import ElementType, MatchType, RetrievedElement
from gridsight.retrieval.reranker import (
    SentenceTransformerRerankerService,
    get_reranker_service,
)


def _make_candidate(
    element_id: str,
    content_text: str,
    score: float = 0.5,
    page: int = 1,
) -> RetrievedElement:
    return RetrievedElement(
        element_id=element_id,
        revision_id=uuid4(),
        document_id="PV-DOC-001",
        page_number=page,
        content_text=content_text,
        element_type=ElementType.TEXT_PARA,
        score=score,
        match_type=MatchType.HYBRID,
        content_hash_sha256="abc123hash",
        access_groups=["default", "technicians"],
    )


def test_reranker_factory_returns_pretrained_cross_encoder(tmp_path):
    from unittest.mock import MagicMock

    settings = MagicMock(
        reranker_model="BAAI/bge-reranker-v2-m3", finetuned_reranker_path=str(tmp_path / "none")
    )
    service = get_reranker_service(settings)
    assert isinstance(service, SentenceTransformerRerankerService)
    assert service.model_name_or_path == "BAAI/bge-reranker-v2-m3"


def test_cross_encoder_scores_order_and_truncate():
    from unittest.mock import MagicMock

    svc = SentenceTransformerRerankerService("any")
    svc._model = MagicMock()
    svc._model.predict.return_value = [0.1, 0.9, 0.5]
    cands = [_make_candidate("P1", "a"), _make_candidate("P2", "b"), _make_candidate("P3", "c")]

    results = svc.rerank("AL-01 ?", cands, top_k=2)

    assert [r.element_id for r in results] == ["P2", "P3"]
    assert results[0].match_type == MatchType.RERANKED
    assert results[0].structured_data["rerank_score"] == 0.9
    assert svc.rerank("q", []) == []


def test_rerank_batches_by_length_and_keeps_each_score_with_its_candidate():
    from unittest.mock import MagicMock

    import gridsight.retrieval.reranker as reranker_mod

    svc = SentenceTransformerRerankerService("any")
    svc._model = MagicMock()
    # Score = passage length, so a score attached to the wrong candidate would show.
    svc._model.predict.side_effect = lambda pairs: [float(len(p)) for _, p in pairs]
    lengths = [9, 1, 7, 3, 8, 2, 6]
    cands = [_make_candidate(f"P{i}", "x" * n) for i, n in enumerate(lengths)]

    results = svc.rerank("q", cands, top_k=len(cands))

    assert [r.structured_data["rerank_score"] for r in results] == sorted(
        map(float, lengths), reverse=True
    )
    assert all(r.score == len(r.content_text) for r in results)
    batches = [[len(p) for _, p in c.args[0]] for c in svc._model.predict.call_args_list]
    assert all(len(b) <= reranker_mod._RERANK_CHUNK for b in batches)
    assert [n for b in batches for n in b] == sorted(lengths)
