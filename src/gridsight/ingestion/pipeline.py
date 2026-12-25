"""Two-phase document ingestion pipeline with multi-store consistency.

Phase 1 writes a DRAFT revision to MinIO, Qdrant and PostgreSQL and validates counts.
Phase 2 atomically flips documents.active_revision_id in PostgreSQL. On any failure the
draft's vectors, assets and rows are removed; the previously active revision is never touched.
"""

from __future__ import annotations

import hashlib
import io
import logging
import time
import uuid
from pathlib import Path
from typing import Any
from uuid import UUID

from PIL import Image
from qdrant_client.http import models as qmodels

from gridsight.config import Settings, get_settings
from gridsight.domain.models import (
    ElementType,
    ExtractedChunk,
    IngestionResult,
    ValidationReport,
)
from gridsight.ingestion.chunker import DocumentChunker
from gridsight.ingestion.embedder import EmbeddingService, get_embedding_service
from gridsight.ingestion.extractor import PDFExtractor
from gridsight.ingestion.progress import report
from gridsight.storage.minio import MinIOStorageAdapter
from gridsight.storage.postgres import PostgresStorageAdapter
from gridsight.storage.qdrant import QdrantStorageAdapter

logger = logging.getLogger(__name__)

EMBED_BATCH_SIZE = 32


def _batched_embed(
    fn: Any, items: list[Any], batch_size: int = EMBED_BATCH_SIZE, stage: str = "embedding"
) -> list[Any]:
    out: list[Any] = []
    for i in range(0, len(items), batch_size):
        out.extend(fn(items[i : i + batch_size]))
        report(stage, len(out), len(items))
    return out


def _pixel_digest(image: bytes) -> str:
    """Identity of what the image encoder sees: the RGB pixels.

    Not the file's hash: the same figure extracted on Windows and in the Linux container is
    compressed into different PNG bytes.
    """
    with Image.open(io.BytesIO(image)) as img:
        rgb = img.convert("RGB")
    return hashlib.sha256(f"{rgb.size}".encode() + rgb.tobytes()).hexdigest()


class DocumentIngestionPipeline:
    """Orchestrates end-to-end ingestion of technical manuals across PostgreSQL, Qdrant, MinIO."""

    def __init__(
        self,
        settings: Settings | None = None,
        postgres: PostgresStorageAdapter | None = None,
        minio: MinIOStorageAdapter | None = None,
        qdrant: QdrantStorageAdapter | None = None,
        extractor: PDFExtractor | None = None,
        chunker: DocumentChunker | None = None,
        embedder: EmbeddingService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.postgres = postgres or PostgresStorageAdapter(self.settings)
        self.minio = minio or MinIOStorageAdapter(self.settings)
        self.qdrant = qdrant or QdrantStorageAdapter(self.settings)
        self.extractor = extractor or PDFExtractor(ocr_languages=self.settings.ocr_languages)
        self.chunker = chunker or DocumentChunker()
        self.embedder = embedder or get_embedding_service(settings=self.settings)

    def ingest(
        self,
        pdf_path: str | Path,
        document_id: str,
        revision: str,
        title: str | None = None,
        equipment_family: str | None = None,
        access_groups: list[str] | None = None,
        document_type: str | None = None,
        publisher: str | None = None,
        publication_year: int | None = None,
        topic: str | None = None,
        source_url: str | None = None,
    ) -> IngestionResult:
        """Execute two-phase ingestion of a technical PDF manual.

        `title`, `equipment_family`, `access_groups` and the bibliographic metadata
        (`document_type`, `publisher`, `publication_year`, `topic`, `source_url`) default to
        the values already registered for the document (or to the document ID / empty for a
        new document).
        """
        start_time = time.perf_counter()
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"Source PDF does not exist: {path}")

        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()

        # Idempotency: identical active content under the same label => no-op.
        active_rev = self.postgres.get_active_revision_by_hash(document_id, file_hash)
        if active_rev and active_rev.get("revision") == revision:
            rev_uuid = UUID(str(active_rev["id"]))
            return IngestionResult(
                document_id=document_id,
                revision=revision,
                revision_id=rev_uuid,
                status="unchanged",
                element_count=self.postgres.count_elements_by_revision(rev_uuid),
                message="Identical active revision already exists. Zero rows modified.",
                duration_seconds=time.perf_counter() - start_time,
            )

        self.minio.ensure_bucket()
        self.qdrant.ensure_collections()
        self.postgres.register_document(
            document_id=document_id,
            title=title,
            document_type=document_type,
            equipment_family=equipment_family,
            access_groups=access_groups,
            publisher=publisher,
            publication_year=publication_year,
            topic=topic,
            source_filename=path.name,
            source_url=source_url,
        )
        doc = self.postgres.get_document(document_id) or {}
        groups = list(doc.get("access_groups") or ["default"])
        equipment_family = str(doc.get("equipment_family") or "")

        minio_pdf_key = f"originals/{document_id}/{revision}/{path.name}"
        # Raises RevisionConflictError if this label is already active with other content.
        rev_id = self.postgres.create_revision(
            document_id=document_id,
            revision=revision,
            file_hash_sha256=file_hash,
            minio_pdf_key=minio_pdf_key,
        )
        # A reset draft may carry stale vectors/assets from a previous failed attempt.
        self._cleanup_draft(rev_id, document_id, revision)

        try:
            chunks = self.chunker.process(self.extractor.extract(path))

            self.minio.upload_file(path, minio_pdf_key, content_type="application/pdf")
            asset_count = 1
            for chunk in chunks:
                if chunk.image_bytes:
                    asset_key = f"figures/{document_id}/{revision}/{chunk.element_id}.png"
                    self.minio.upload_bytes(chunk.image_bytes, asset_key, content_type="image/png")
                    chunk.structured_data["minio_asset_key"] = asset_key
                    asset_count += 1

            text_chunks = [c for c in chunks if c.element_type != ElementType.FIGURE]
            visual_chunks = [c for c in chunks if c.element_type == ElementType.FIGURE]

            text_embeddings, visual_embeddings = self._embed(
                document_id, text_chunks, visual_chunks
            )

            text_points, text_rows = self._build_records(
                text_chunks, text_embeddings, rev_id, document_id, equipment_family, groups
            )
            visual_points, visual_rows = self._build_records(
                visual_chunks, visual_embeddings, rev_id, document_id, equipment_family, groups
            )

            self.qdrant.upsert_points(self.qdrant.TEXT_COLLECTION, text_points)
            self.qdrant.upsert_points(self.qdrant.VISUAL_COLLECTION, visual_points)
            self.postgres.insert_elements(text_rows + visual_rows)

            validation = self._validate_ingestion(rev_id, chunks, minio_pdf_key)
            if not validation.is_valid:
                raise ValueError(f"Ingestion validation failed: {'; '.join(validation.errors)}")

            self.postgres.activate_revision(
                document_id=document_id,
                revision_id=rev_id,
                validation_report=validation.model_dump(),
            )
            return IngestionResult(
                document_id=document_id,
                revision=revision,
                revision_id=rev_id,
                status="active",
                element_count=len(chunks),
                vector_count=len(text_points) + len(visual_points),
                asset_count=asset_count,
                message="Revision validated and activated successfully.",
                duration_seconds=time.perf_counter() - start_time,
            )

        except Exception as e:
            self.postgres.mark_revision_failed(rev_id, {"error": str(e), "failed_at": time.time()})
            self._cleanup_draft(rev_id, document_id, revision)
            raise

    def _embed(
        self,
        document_id: str,
        text_chunks: list[ExtractedChunk],
        visual_chunks: list[ExtractedChunk],
    ) -> tuple[list[list[float]], list[list[float]]]:
        """Vectors of a new revision; content the active revision already holds is not re-encoded.

        A vector depends only on the content and the embedding model, and re-processing a
        document after an extractor change leaves most of its passages and images identical.
        """
        texts = [c.content_text for c in text_chunks]
        image_bytes = [c.image_bytes or b"" for c in visual_chunks]
        digests = [_pixel_digest(image) for image in image_bytes]
        known_texts: dict[str, list[float]] = {}
        known_images: dict[str, list[float]] = {}
        active = self.postgres.get_active_revision(document_id)
        if active:
            model_id = self.embedder.model_id
            known_texts = self.qdrant.revision_vectors(
                self.qdrant.TEXT_COLLECTION, active["id"], model_id, key="content_text"
            )
            stored = self.qdrant.revision_vectors(
                self.qdrant.VISUAL_COLLECTION, active["id"], model_id, key="minio_asset_key"
            )
            known_images = {
                _pixel_digest(self.minio.download_bytes(key)): vector
                for key, vector in stored.items()
            }

        new_texts = list(dict.fromkeys(t for t in texts if t not in known_texts))
        # One entry per distinct image: icons repeated across pages are encoded once.
        new_images = {
            digest: image
            for digest, image in zip(digests, image_bytes, strict=True)
            if digest not in known_images
        }
        logger.info(
            "%s: encoding %d new text(s) and %d new image(s); the rest is unchanged",
            document_id,
            len(new_texts),
            len(new_images),
        )
        encoded = _batched_embed(self.embedder.embed_text, new_texts, stage="embedding text chunks")
        known_texts |= dict(zip(new_texts, encoded, strict=True))
        if new_images:
            # Both encoders together (~5 GB) do not leave room to encode images in the 6 GB
            # container; the text encoder is loaded again when next needed.
            release = getattr(self.embedder, "release_text_model", None)
            if release is not None:
                release()
        encoded = _batched_embed(
            self.embedder.embed_image, list(new_images.values()), stage="embedding figures"
        )
        known_images |= dict(zip(new_images, encoded, strict=True))
        return [known_texts[t] for t in texts], [known_images[d] for d in digests]

    def _cleanup_draft(self, rev_id: UUID, document_id: str, revision: str) -> None:
        """Remove vectors, element rows and assets of a NON-active revision (best effort)."""
        self.qdrant.delete_revision_everywhere(rev_id)
        try:
            self.postgres.delete_elements_by_revision(rev_id)
        except Exception:
            logger.exception("PostgreSQL cleanup failed for revision %s", rev_id)
        for prefix in (
            f"figures/{document_id}/{revision}/",
            f"originals/{document_id}/{revision}/",
        ):
            try:
                self.minio.delete_objects_by_prefix(prefix)
            except Exception:
                logger.exception("MinIO cleanup failed for prefix %s", prefix)

    def _build_records(
        self,
        chunks: list[ExtractedChunk],
        embeddings: list[list[float]],
        rev_id: UUID,
        document_id: str,
        equipment_family: str,
        groups: list[str],
    ) -> tuple[list[qmodels.PointStruct], list[dict[str, Any]]]:
        """Build Qdrant points and PostgreSQL rows for one modality."""
        if len(chunks) != len(embeddings):
            raise ValueError(f"Embedding count {len(embeddings)} != chunk count {len(chunks)}")
        points: list[qmodels.PointStruct] = []
        rows: list[dict[str, Any]] = []
        for chunk, emb in zip(chunks, embeddings, strict=True):
            point_id = uuid.uuid5(uuid.NAMESPACE_DNS, f"{rev_id}:{chunk.element_id}")
            asset_key = chunk.structured_data.get("minio_asset_key")
            payload: dict[str, Any] = {
                "revision_id": str(rev_id),
                "document_id": document_id,
                "element_id": chunk.element_id,
                "element_type": chunk.element_type.value,
                "page_number": chunk.page_number,
                "access_groups": groups,
                "equipment_type": equipment_family,
                "content_text": chunk.content_text,
                "content_hash": chunk.content_hash_sha256,
                "embedding_model": self.embedder.model_id,
            }
            if chunk.element_type == ElementType.FIGURE:
                payload |= {
                    "minio_asset_key": asset_key or "",
                    "caption": chunk.caption,
                    "is_technical_diagram": chunk.structured_data.get("is_technical_diagram", True),
                    "image_kind": chunk.structured_data.get("image_kind", "technical_diagram"),
                }
            points.append(qmodels.PointStruct(id=str(point_id), vector=emb, payload=payload))
            rows.append(
                {
                    "revision_id": rev_id,
                    "element_id": chunk.element_id,
                    "element_type": chunk.element_type.value,
                    "page_number": chunk.page_number,
                    "content_text": chunk.content_text,
                    "structured_data": chunk.structured_data,
                    "content_hash_sha256": chunk.content_hash_sha256,
                    "minio_asset_key": asset_key,
                    "qdrant_point_id": point_id,
                    "access_groups": groups,
                    "equipment_type": equipment_family,
                }
            )
        return points, rows

    def _validate_ingestion(
        self,
        rev_id: UUID,
        expected_chunks: list[ExtractedChunk],
        minio_pdf_key: str,
    ) -> ValidationReport:
        """Verify storage consistency across PostgreSQL, Qdrant and MinIO before activation."""
        errors: list[str] = []
        expected = len(expected_chunks)

        pg_count = self.postgres.count_elements_by_revision(rev_id)
        if pg_count != expected:
            errors.append(f"PostgreSQL element count mismatch: {pg_count} != {expected}")

        text_count = self.qdrant.count_revision_points(self.qdrant.TEXT_COLLECTION, rev_id)
        visual_count = self.qdrant.count_revision_points(self.qdrant.VISUAL_COLLECTION, rev_id)
        total_vectors = text_count + visual_count
        if total_vectors != expected:
            errors.append(
                f"Qdrant point count mismatch: {total_vectors} "
                f"({text_count} text + {visual_count} visual) != {expected}"
            )

        pdf_ok = self.minio.object_exists(minio_pdf_key)
        if not pdf_ok:
            errors.append(f"MinIO source PDF missing: {minio_pdf_key}")

        # Unavailable conditions are reported, never hidden (scanned pages without OCR text).
        warnings: list[str] = []
        for status, reason in (
            ("unavailable", "Tesseract OCR is not installed"),
            ("no_text", "OCR found no readable text"),
        ):
            pages = sorted(
                {
                    c.page_number
                    for c in expected_chunks
                    if c.structured_data.get("ocr_status") == status
                }
            )
            if pages:
                warnings.append(f"Scanned page(s) {pages} not indexed as text: {reason}")

        return ValidationReport(
            is_valid=not errors,
            total_elements=expected,
            text_elements=text_count,
            visual_elements=visual_count,
            vector_count=total_vectors,
            minio_assets_verified=int(pdf_ok),
            embedding_model=self.embedder.model_id,
            errors=errors,
            warnings=warnings,
        )
