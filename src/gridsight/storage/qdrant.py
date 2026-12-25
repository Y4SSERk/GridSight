"""Qdrant storage adapter for dense text and visual vector collections.

Qdrant stores no mutable authority flags: every search is scoped to revision IDs that
PostgreSQL resolved as active, and results are revalidated against PostgreSQL afterwards.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any, cast
from uuid import UUID

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from gridsight.config import Settings, get_settings
from gridsight.domain.models import ElementType, MatchType, RetrievedElement

logger = logging.getLogger(__name__)

_NIL_UUID = UUID(int=0)


def _revision_filter(
    revision_ids: list[UUID] | list[str], access_groups: list[str] | None = None
) -> qmodels.Filter:
    conditions: list[qmodels.Condition] = [
        qmodels.FieldCondition(
            key="revision_id", match=qmodels.MatchAny(any=[str(r) for r in revision_ids])
        )
    ]
    if access_groups is not None:
        conditions.append(
            qmodels.FieldCondition(key="access_groups", match=qmodels.MatchAny(any=access_groups))
        )
    return qmodels.Filter(must=conditions)


# Per-request timeout: searches take milliseconds; batch upserts during ingestion a few seconds.
QDRANT_TIMEOUT_SECONDS = 30


class QdrantStorageAdapter:
    """Manages Qdrant vector collections and revision-filtered upserts/deletions."""

    TEXT_COLLECTION = "text_chunks"
    VISUAL_COLLECTION = "visual_elements"
    VECTOR_DIM = 1024

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        prefix = self.settings.qdrant_collection_prefix
        self.TEXT_COLLECTION = f"{prefix}{QdrantStorageAdapter.TEXT_COLLECTION}"
        self.VISUAL_COLLECTION = f"{prefix}{QdrantStorageAdapter.VISUAL_COLLECTION}"
        # Plain HTTP is acceptable only because Qdrant is bound to localhost / the compose
        # network; put TLS in front before exposing it beyond this host.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*insecure connection.*")
            self.client = QdrantClient(
                host=self.settings.qdrant_host,
                port=self.settings.qdrant_port,
                api_key=self.settings.qdrant_api_key or None,
                https=False,
                timeout=QDRANT_TIMEOUT_SECONDS,
            )

    def ensure_collections(self) -> None:
        """Ensure text_chunks and visual_elements collections and payload indexes exist."""
        existing = {c.name for c in self.client.get_collections().collections}
        for coll_name in (self.TEXT_COLLECTION, self.VISUAL_COLLECTION):
            if coll_name in existing:
                continue
            self.client.create_collection(
                collection_name=coll_name,
                vectors_config=qmodels.VectorParams(
                    size=self.VECTOR_DIM, distance=qmodels.Distance.COSINE
                ),
            )
            for field in ("revision_id", "access_groups", "element_id", "document_id"):
                self.client.create_payload_index(
                    collection_name=coll_name,
                    field_name=field,
                    field_schema=qmodels.PayloadSchemaType.KEYWORD,
                )

    def upsert_points(
        self,
        collection_name: str,
        points: list[qmodels.PointStruct],
        batch_size: int = 100,
    ) -> None:
        """Batch upsert points into the specified collection."""
        for i in range(0, len(points), batch_size):
            self.client.upsert(collection_name=collection_name, points=points[i : i + batch_size])

    def count_revision_points(self, collection_name: str, revision_id: str | UUID) -> int:
        """Count the number of points matching a specific revision_id."""
        return self.client.count(
            collection_name=collection_name,
            count_filter=_revision_filter([str(revision_id)]),
            exact=True,
        ).count

    def revision_vectors(
        self, collection_name: str, revision_id: str | UUID, embedding_model: str, key: str
    ) -> dict[str, list[float]]:
        """A revision's vectors by the value of payload field `key`, for one embedding model."""
        found: dict[str, list[float]] = {}
        offset: Any = None
        while True:
            points, offset = self.client.scroll(
                collection_name=collection_name,
                scroll_filter=_revision_filter([str(revision_id)]),
                limit=256,
                offset=offset,
                with_payload=[key, "embedding_model"],
                with_vectors=True,
            )
            for point in points:
                payload = point.payload or {}
                value = payload.get(key)
                same_model = payload.get("embedding_model") == embedding_model
                if value and same_model and isinstance(point.vector, list):
                    found[str(value)] = cast("list[float]", point.vector)
            if offset is None:
                return found

    def delete_revision_points(self, collection_name: str, revision_id: str | UUID) -> None:
        """Delete all points associated with a specific revision_id."""
        self.client.delete(
            collection_name=collection_name,
            points_selector=qmodels.FilterSelector(filter=_revision_filter([str(revision_id)])),
        )

    def delete_revision_everywhere(self, revision_id: str | UUID) -> None:
        """Delete a revision's points from both collections (failed-ingestion cleanup)."""
        for coll in (self.TEXT_COLLECTION, self.VISUAL_COLLECTION):
            try:
                self.delete_revision_points(coll, revision_id)
            except Exception:
                logger.exception("Qdrant cleanup failed for %s in %s", revision_id, coll)

    def search_text(
        self,
        query_vector: list[float],
        revision_ids: list[UUID],
        access_groups: list[str],
        limit: int = 10,
    ) -> list[RetrievedElement]:
        """Search text_chunks by dense vector, scoped to active revisions and access groups."""
        if not access_groups or not query_vector or not revision_ids:
            return []
        response = self.client.query_points(
            collection_name=self.TEXT_COLLECTION,
            query=query_vector,
            query_filter=_revision_filter(revision_ids, access_groups),
            limit=limit,
        )
        return [self._map_scored_point(p, MatchType.DENSE_TEXT) for p in response.points]

    def search_visual(
        self,
        query_vector: list[float],
        revision_ids: list[UUID],
        access_groups: list[str],
        limit: int = 5,
        is_technical_only: bool = False,
    ) -> list[RetrievedElement]:
        """Search visual_elements by vector; optionally keep technical diagrams only."""
        if not access_groups or not query_vector or not revision_ids:
            return []
        query_filter = _revision_filter(revision_ids, access_groups)
        if is_technical_only:
            # Filtering server-side avoids over-fetching and keeps `limit` exact.
            query_filter.must_not = [
                qmodels.FieldCondition(
                    key="is_technical_diagram", match=qmodels.MatchValue(value=False)
                ),
                qmodels.FieldCondition(
                    key="image_kind", match=qmodels.MatchValue(value="cover_illustration")
                ),
            ]
        response = self.client.query_points(
            collection_name=self.VISUAL_COLLECTION,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
        )
        return [self._map_scored_point(p, MatchType.VISUAL) for p in response.points]

    @staticmethod
    def _map_scored_point(point: qmodels.ScoredPoint, match_type: MatchType) -> RetrievedElement:
        """Map a Qdrant ScoredPoint to the unified RetrievedElement domain model."""
        payload = point.payload or {}
        rev_id_str = payload.get("revision_id")
        return RetrievedElement(
            element_id=str(payload.get("element_id", "")),
            revision_id=UUID(str(rev_id_str)) if rev_id_str else _NIL_UUID,
            document_id=str(payload.get("document_id", "")),
            page_number=int(payload.get("page_number", 1)),
            content_text=str(payload.get("content_text", "")),
            element_type=ElementType(payload.get("element_type", "text_para")),
            score=float(point.score),
            match_type=match_type,
            content_hash_sha256=str(payload.get("content_hash", "")),
            minio_asset_key=payload.get("minio_asset_key") or None,
            access_groups=list(payload.get("access_groups", [])),
            equipment_type=payload.get("equipment_type"),
            structured_data={
                "is_technical_diagram": payload.get("is_technical_diagram"),
                "image_kind": payload.get("image_kind"),
                "caption": payload.get("caption"),
                "embedding_model": payload.get("embedding_model"),
            },
        )
