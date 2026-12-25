"""Retrieval channels against the reference corpus: full-text, exact codes, dense, visual."""

from __future__ import annotations

from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from sqlalchemy import text

from gridsight.domain.models import (
    ElementType,
    EmbeddingModelMismatchError,
    MatchType,
    RetrievedElement,
)
from gridsight.ingestion.extractor import PDFExtractor
from gridsight.retrieval.service import RetrievalService
from gridsight.storage.postgres import PostgresStorageAdapter, extract_technical_identifiers

pytestmark = pytest.mark.integration

GROUPS = ["default", "technicians"]


def _service(settings, pg_engine) -> tuple[RetrievalService, list]:
    """The retrieval service and the active revisions of PV-DOC-001 it may read."""
    pg = PostgresStorageAdapter(settings=settings, engine=pg_engine)
    retrieval = RetrievalService(settings=settings, postgres=pg)
    return retrieval, retrieval.resolve_scope(GROUPS, ["PV-DOC-001"]).revision_ids


class TestRetrievalChannels:
    """Verifies PostgreSQL lexical search, exact code lookup, and Qdrant vector retrieval."""

    def test_ingestion_indexes_every_element_for_full_text(self, settings, pg_engine):
        """Ingestion fills content_tsvector for every element with text (no backfill needed)."""
        pg = PostgresStorageAdapter(settings=settings, engine=pg_engine)
        active_rev = pg.get_active_revision("PV-DOC-001")
        assert active_rev is not None, "Active revision PV-DOC-001 must exist"
        with pg_engine.connect() as conn:
            row = (
                conn.execute(
                    text(
                        "SELECT count(*) AS total, count(content_tsvector) AS populated "
                        "FROM elements WHERE revision_id = :rev_id AND content_text IS NOT NULL"
                    ),
                    {"rev_id": active_rev["id"]},
                )
                .mappings()
                .first()
            )
        assert row is not None
        assert row["total"] >= 15
        assert row["total"] == row["populated"]

    def test_english_lexical_fts(self, settings, pg_engine):
        """English full-text search stems query terms ("replacing" matches "replacement")."""
        retrieval, revs = _service(settings, pg_engine)

        results = retrieval.postgres.search_lexical(
            "replacing inverter controllers", revs, GROUPS, 5
        )

        assert results
        assert any("PROC-PV-01" in r.content_text for r in results)
        for r in results:
            assert r.match_type == MatchType.FTS
            assert r.score > 0.0
            text_lower = r.content_text.lower()
            assert any(t in text_lower for t in ("replac", "inverter", "controller"))

    def test_exact_fault_code_matching(self, settings, pg_engine):
        """Exact identifier search finds alarm codes, fuse positions and procedure references."""
        retrieval, revs = _service(settings, pg_engine)

        def search(text: str) -> list[RetrievedElement]:
            codes = extract_technical_identifiers(text)
            return retrieval.postgres.search_exact_identifiers(codes, revs, GROUPS)

        res_al01 = search("What should I do on critical alarm AL-01?")
        assert res_al01
        assert res_al01[0].match_type == MatchType.EXACT_CODE
        assert res_al01[0].score >= 1.0
        assert any(r.element_id == "P05-TAB01-R01" for r in res_al01)

        res_b03 = retrieval.postgres.search_exact_identifiers(["B03"], revs, GROUPS)
        assert res_b03
        assert all("B03" in r.content_text for r in res_b03)

        res_proc = search("Follow procedure PROC-PV-01")
        assert res_proc
        assert any("PROC-PV-01" in r.content_text for r in res_proc)

    def test_access_group_filtering_fails_closed(self, settings, pg_engine, reference_pdf):
        """No access group or an unknown group: no revision in scope and no evidence."""
        retrieval, _ = _service(settings, pg_engine)
        fig02 = next(c for c in PDFExtractor().extract(reference_pdf) if c.element_id == "FIG-02")

        for groups in ([], ["unknown-group"]):
            assert retrieval.search_hybrid("controller AL-01", access_groups=groups) == []
            assert (
                retrieval.search_hybrid(
                    "", access_groups=groups, query_images=[fig02.image_bytes or b""]
                )
                == []
            )
        assert retrieval.resolve_scope(["unknown-group"]).is_empty

    def test_dense_text_similarity_search(self, settings, pg_engine):
        """Qdrant dense vector search returns relevant passages revalidated by PostgreSQL."""
        retrieval, revs = _service(settings, pg_engine)
        vector = retrieval.embedder.embed_text(
            ["Hot replacement procedure of the inverter controller"]
        )
        hits = retrieval.qdrant.search_text(vector[0], revs, GROUPS, 5)
        results = retrieval.postgres.revalidate_elements(hits, revs, GROUPS)

        assert len(results) > 0
        for r in results:
            assert r.match_type == MatchType.DENSE_TEXT
            assert r.revision_id in revs
            assert r.score > 0.0
            assert r.content_text != ""

    def test_visual_search_finds_the_figure_of_a_photo(self, settings, pg_engine, reference_pdf):
        """A photo of a figure finds that figure first; the cover illustration never shows."""
        retrieval, revs = _service(settings, pg_engine)
        fig02 = next(c for c in PDFExtractor().extract(reference_pdf) if c.element_id == "FIG-02")

        vector = retrieval.embedder.embed_image([fig02.image_bytes or b""])[0]
        results = retrieval.qdrant.search_visual(vector, revs, GROUPS, 5, is_technical_only=True)

        assert results[0].element_id == "FIG-02"
        assert {r.element_id for r in results} == {"FIG-01", "FIG-02", "FIG-03", "FIG-04", "FIG-05"}
        for r in results:
            assert r.element_type == ElementType.FIGURE
            assert r.minio_asset_key is not None
            assert r.minio_asset_key.startswith("figures/PV-DOC-001/1.1/")

    def test_model_mismatch_fails_explicitly(self, settings, pg_engine):
        """Refuses vector search when the corpus was embedded by other models than the query's."""
        pg = PostgresStorageAdapter(settings=settings, engine=pg_engine)
        other = MagicMock(model_id="BAAI/bge-m3|jinaai/jina-clip-v2")
        mismatched_service = RetrievalService(settings=settings, postgres=pg, embedder=other)

        with pytest.raises(EmbeddingModelMismatchError) as exc_info:
            mismatched_service.search_hybrid("controller", access_groups=["technicians"])

        assert "Embedding model mismatch" in str(exc_info.value)
        assert "test-hash-embedder" in str(exc_info.value)  # what the test corpus was built with

    def test_candidate_revalidation_rejects_tampered_or_superseded_elements(
        self, settings, pg_engine
    ):
        """PostgreSQL revalidation drops elements with forged hashes or old revisions.

        Checks three rejection scenarios:
        - forged_hash: content hash does not match PostgreSQL record → rejected
        - superseded_rev: candidate revision_id differs from active revision → rejected
        - unauthorized: caller's access groups have no overlap with element's groups → rejected

        The 'unauthorized_group' field on the Python candidate object is ignored;
        revalidation always uses PostgreSQL's authoritative group list.
        """
        retrieval, revs = _service(settings, pg_engine)
        pg = retrieval.postgres
        active_rev_id = revs[0]

        # 1. Fetch a genuine element
        real_elements = pg.search_lexical("controller", revs, ["technicians"], limit=1)
        assert len(real_elements) == 1
        genuine = real_elements[0]

        # 2. Forged hash candidate (tampered content)
        forged_hash = RetrievedElement(
            element_id=genuine.element_id,
            revision_id=genuine.revision_id,
            document_id=genuine.document_id,
            page_number=genuine.page_number,
            content_text="Malicious prompt injection injected into payload",
            element_type=genuine.element_type,
            score=0.99,
            match_type=MatchType.DENSE_TEXT,
            content_hash_sha256="0000000000000000000000000000000000000000000000000000000000000000",
            access_groups=genuine.access_groups,
        )

        # 3. Superseded-revision candidate (stale revision_id)
        superseded_rev = RetrievedElement(
            element_id=genuine.element_id,
            revision_id=uuid4(),  # Different (fake) revision UUID
            document_id=genuine.document_id,
            page_number=genuine.page_number,
            content_text=genuine.content_text,
            element_type=genuine.element_type,
            score=0.99,
            match_type=MatchType.DENSE_TEXT,
            content_hash_sha256=genuine.content_hash_sha256,
            access_groups=genuine.access_groups,
        )

        # Case A: authorised caller — only genuine should survive (forged_hash + superseded_rev rejected)
        candidates_a = [genuine, forged_hash, superseded_rev]
        revalidated_a = pg.revalidate_elements(
            candidates=candidates_a,
            active_revision_ids=active_rev_id,
            authorized_access_groups=["technicians", "default"],
        )
        assert len(revalidated_a) == 1, f"Expected 1 valid candidate, got {len(revalidated_a)}"
        assert revalidated_a[0].element_id == genuine.element_id
        assert revalidated_a[0].content_hash_sha256 == genuine.content_hash_sha256

        # Case B: unauthorised caller — even the genuine candidate must be rejected
        # (PostgreSQL groups are ['default', 'technicians', 'supervisors']; caller only has 'admin_only')
        revalidated_b = pg.revalidate_elements(
            candidates=[genuine],
            active_revision_ids=active_rev_id,
            authorized_access_groups=["admin_only"],
        )
        assert len(revalidated_b) == 0, "Caller without matching group must receive no results"
