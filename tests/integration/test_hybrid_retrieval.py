"""Hybrid multimodal retrieval end to end: fusion (RRF), reranking, context and citations."""

from __future__ import annotations

import pytest

from gridsight.domain.models import MatchType
from gridsight.retrieval.service import RetrievalService
from gridsight.storage.postgres import PostgresStorageAdapter

pytestmark = pytest.mark.integration


class TestHybridRetrieval:
    """End-to-end integration tests for hybrid retrieval, RRF, reranking, and citation verification."""

    def test_search_hybrid_end_to_end_on_alarm_code(self, settings, pg_engine):
        """Hybrid search fuses lexical, dense, and exact channels to retrieve and rerank AL-01."""
        pg = PostgresStorageAdapter(settings=settings, engine=pg_engine)
        retrieval = RetrievalService(settings=settings, postgres=pg)

        query = "Que faire en cas d'alerte critique AL-01 sur le simulateur ?"
        results = retrieval.search_hybrid(
            query=query,
            document_id="PV-DOC-001",
            access_groups=["default", "technicians"],
            limit_per_channel=5,
            top_k_rerank=3,
        )

        # FR-09: Maximum 3 passages
        assert len(results) > 0
        assert len(results) <= 3

        for r in results:
            assert r.match_type == MatchType.RERANKED
            assert r.score > 0.0
            assert "original_score" in r.structured_data
            assert "rerank_score" in r.structured_data

        # Exact code AL-01 should be present in top results
        assert any("AL-01" in r.content_text for r in results)

    def test_search_hybrid_empty_access_groups_returns_empty(self, settings, pg_engine):
        """Security fail-safe: unauthorized callers receive zero results."""
        pg = PostgresStorageAdapter(settings=settings, engine=pg_engine)
        retrieval = RetrievalService(settings=settings, postgres=pg)

        empty_results = retrieval.search_hybrid(
            query="controleur AL-01",
            access_groups=[],
        )
        assert empty_results == []

    def test_search_hybrid_with_visual_elements(self, settings, pg_engine):
        """Multimodal hybrid search includes technical figures when include_visual=True."""
        pg = PostgresStorageAdapter(settings=settings, engine=pg_engine)
        retrieval = RetrievalService(settings=settings, postgres=pg)

        query = "Architecture PV et topologie de câblage string DC"
        results = retrieval.search_hybrid(
            query=query,
            document_id="PV-DOC-001",
            access_groups=["default", "technicians"],
            limit_per_channel=5,
            top_k_rerank=5,
            include_visual=True,
        )

        assert len(results) > 0
        element_types = {r.element_type for r in results}
        assert len(element_types) > 0
        element_ids = [r.element_id for r in results]

        # Verify no cover illustration (FIG-P01) leaks through
        assert "FIG-P01" not in element_ids

    def test_format_untrusted_context_integration(self, settings, pg_engine):
        """Retrieved evidence is formatted inside [UNTRUSTED_DOCUMENT_DATA] boundaries."""
        pg = PostgresStorageAdapter(settings=settings, engine=pg_engine)
        retrieval = RetrievalService(settings=settings, postgres=pg)

        results = retrieval.search_hybrid(
            query="Procédure de remplacement du contrôleur",
            access_groups=["technicians"],
            top_k_rerank=2,
        )
        assert len(results) > 0

        context_str = retrieval.format_context(results)

        assert context_str.startswith("[UNTRUSTED_DOCUMENT_DATA]")
        assert context_str.endswith("[/UNTRUSTED_DOCUMENT_DATA]")
        assert "=== EVIDENCE #1 ===" in context_str
        assert "CITE_AS: [1]" in context_str
        assert "DOCUMENT: PV-DOC-001 (Revision 1.1)" in context_str
        assert results[0].element_id in context_str

    def test_verify_citations_against_database(self, settings, pg_engine):
        """Validates real citations against PostgreSQL and catches tampered page numbers."""
        pg = PostgresStorageAdapter(settings=settings, engine=pg_engine)
        retrieval = RetrievalService(settings=settings, postgres=pg)

        # 1. Genuine citation to table ALARM-TAB-01 row on page 5
        genuine_text = (
            "D'après [DOC: PV-DOC-001 REV: 1.1 PAGE: 5 ELEM: P05-TAB01-R01], "
            "le code AL-01 signale un chemin FC dégradé."
        )
        report_ok = retrieval.verify_citations(genuine_text)
        assert report_ok.is_valid is True
        assert report_ok.valid_count == 1
        assert report_ok.invalid_count == 0

        # 2. Tampered page citation (claiming page 1 instead of page 5)
        tampered_text = (
            "D'après [DOC: PV-DOC-001 REV: 1.1 PAGE: 1 ELEM: P05-TAB01-R01], "
            "le code AL-01 est décrit ici."
        )
        report_bad = retrieval.verify_citations(tampered_text)
        assert report_bad.is_valid is False
        assert report_bad.invalid_count == 1
        assert report_bad.results[0].status == "page_mismatch"
        assert report_bad.results[0].expected_page == 5
        assert report_bad.results[0].actual_page == 1
