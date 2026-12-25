"""Integration tests for the two-phase multi-store document ingestion pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import numpy as np
import pytest
from sqlalchemy import text

from gridsight.domain.models import ValidationReport
from gridsight.ingestion.pipeline import DocumentIngestionPipeline
from gridsight.storage.minio import MinIOStorageAdapter
from gridsight.storage.postgres import PostgresStorageAdapter
from gridsight.storage.qdrant import QdrantStorageAdapter
from tests.doubles import HashEmbedder
from tests.integration.reference_manual import TITLE

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.integration


class TestDocumentIngestionPipeline:
    """Verifies two-phase transactional ingestion across PostgreSQL, Qdrant, and MinIO."""

    def test_full_ingestion_reference_pdf(self, settings, reference_pdf: Path):
        """The reference manual is active across PostgreSQL, Qdrant and MinIO."""
        pipeline = DocumentIngestionPipeline(settings=settings)
        result = pipeline.ingest(
            pdf_path=reference_pdf,
            document_id="PV-DOC-001",
            revision="1.1",
            title=TITLE,
            equipment_family="PV-SITE-01",
        )

        assert result.status in ("active", "unchanged")
        assert result.element_count >= 15
        assert result.revision_id is not None

        # 1. Verify PostgreSQL State (Sole Authority)
        pg = PostgresStorageAdapter(settings)
        doc = pg.get_document("PV-DOC-001")
        assert doc is not None
        assert doc["active_revision_id"] == result.revision_id

        active_rev = pg.get_active_revision("PV-DOC-001")
        assert active_rev is not None
        assert active_rev["id"] == result.revision_id
        assert active_rev["status"] == "active"
        assert active_rev["revision"] == "1.1"

        elements = pg.get_elements_by_revision(result.revision_id)
        assert len(elements) == result.element_count

        # Check key element codes exist
        element_ids = [e["element_id"] for e in elements]
        assert "FIG-01" in element_ids
        assert "FIG-04" in element_ids
        assert any(eid.startswith("P05-TAB") for eid in element_ids)

        # 2. Verify MinIO Assets
        minio = MinIOStorageAdapter(settings)
        pdf_key = f"originals/PV-DOC-001/1.1/{reference_pdf.name}"
        assert minio.object_exists(pdf_key) is True
        assert minio.object_exists("figures/PV-DOC-001/1.1/FIG-01.png") is True
        assert minio.object_exists("figures/PV-DOC-001/1.1/FIG-04.png") is True

        # 3. Verify Qdrant Points
        qdrant = QdrantStorageAdapter(settings)
        text_points = qdrant.count_revision_points(qdrant.TEXT_COLLECTION, result.revision_id)
        visual_points = qdrant.count_revision_points(qdrant.VISUAL_COLLECTION, result.revision_id)
        assert text_points > 0
        assert visual_points == 6  # five technical figures and the cover illustration
        assert text_points + visual_points == result.element_count

    def test_idempotent_reingestion(self, settings, reference_pdf: Path):
        """Re-ingesting an unchanged document returns unchanged status with 0 row modifications."""
        pipeline = DocumentIngestionPipeline(settings=settings)
        pg = PostgresStorageAdapter(settings)

        active_before = pg.get_active_revision("PV-DOC-001")
        assert active_before is not None

        # Re-run ingestion with identical PDF
        result2 = pipeline.ingest(
            pdf_path=reference_pdf,
            document_id="PV-DOC-001",
            revision="1.1",
        )

        assert result2.status == "unchanged"
        assert result2.revision_id == active_before["id"]
        assert "Zero rows modified" in result2.message

        # Assert active_revision_id was not touched
        doc = pg.get_document("PV-DOC-001")
        assert doc["active_revision_id"] == active_before["id"]

    def test_reprocessing_encodes_only_what_changed(self, settings, reference_pdf: Path):
        """Unchanged content keeps its vectors; another embedding model re-encodes everything."""

        class CountingEmbedder(HashEmbedder):
            def __init__(self) -> None:
                self.encoded: list[object] = []

            def embed_text(self, texts):
                self.encoded += texts
                return super().embed_text(texts)

            def embed_image(self, images_bytes):
                self.encoded += images_bytes
                return super().embed_image(images_bytes)

        def ingest(document_id: str, revision: str, embedder: CountingEmbedder):
            pipeline = DocumentIngestionPipeline(settings=settings, embedder=embedder)
            return pipeline.ingest(reference_pdf, document_id=document_id, revision=revision)

        first, again, other = CountingEmbedder(), CountingEmbedder(), CountingEmbedder()
        qdrant, pg = QdrantStorageAdapter(settings), PostgresStorageAdapter(settings)
        try:
            before = ingest("PV-DOC-REUSE", "1.0", first)
            assert first.encoded
            after = ingest("PV-DOC-REUSE", "1.0+reprocessed", again)
            assert again.encoded == []
            assert after.status == "active"
            assert after.vector_count == before.vector_count

            for collection in (qdrant.TEXT_COLLECTION, qdrant.VISUAL_COLLECTION):
                old, new = (
                    qdrant.revision_vectors(
                        collection, r.revision_id, first.model_id, "content_hash"
                    )
                    for r in (before, after)
                )
                assert old
                assert old.keys() == new.keys()
                assert all(np.allclose(old[k], new[k], atol=1e-6) for k in old)

            other.model_id = "another-model"
            ingest("PV-DOC-REUSE", "1.0+other-model", other)
            assert len(other.encoded) == len(first.encoded)
        finally:  # the shared test database must not keep a document of another model
            with pg.engine.begin() as conn:
                params = {"d": "PV-DOC-REUSE"}
                revisions = conn.execute(
                    text("SELECT id FROM document_revisions WHERE document_id = :d"), params
                ).scalars()
                for revision_id in list(revisions):
                    qdrant.delete_revision_everywhere(revision_id)
                conn.execute(
                    text("UPDATE documents SET active_revision_id = NULL WHERE document_id = :d"),
                    params,
                )
                conn.execute(text("DELETE FROM documents WHERE document_id = :d"), params)

    def test_failed_ingestion_aborts_cleanly_without_altering_active_revision(
        self, settings, reference_pdf: Path
    ):
        """Failed validation aborts revision activation and leaves active revision unchanged."""
        pipeline = DocumentIngestionPipeline(settings=settings)
        pg = PostgresStorageAdapter(settings)

        active_before = pg.get_active_revision("PV-DOC-001")
        assert active_before is not None
        active_id_before = active_before["id"]

        # Simulate validation failure on a mock revision 1.2
        bad_report = ValidationReport(
            is_valid=False,
            total_elements=100,
            text_elements=50,
            visual_elements=0,
            vector_count=50,
            minio_assets_verified=0,
            embedding_model="test-hash-embedder",
            errors=["Simulated integrity check failure: vector count mismatch"],
        )

        with (
            patch.object(pipeline, "_validate_ingestion", return_value=bad_report),
            pytest.raises(ValueError, match="Ingestion validation failed"),
        ):
            pipeline.ingest(
                pdf_path=reference_pdf,
                document_id="PV-DOC-001",
                revision="1.2-failed-test",
            )

        # Assert active revision is STILL the previous valid revision
        doc_after = pg.get_document("PV-DOC-001")
        assert doc_after["active_revision_id"] == active_id_before

        active_after = pg.get_active_revision("PV-DOC-001")
        assert active_after["id"] == active_id_before
        assert active_after["status"] == "active"
