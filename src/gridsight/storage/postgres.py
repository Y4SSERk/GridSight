"""PostgreSQL document registry and two-phase revision lifecycle manager.

PostgreSQL is the sole authority for which revision of each document is active.
All search methods operate on an explicit set of active revision IDs resolved once per query.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any
from uuid import UUID

from sqlalchemy import ARRAY, String, bindparam, text
from sqlalchemy.dialects.postgresql import UUID as PG_UUID

from gridsight.config import Settings, get_settings
from gridsight.domain.models import ElementType, MatchType, RetrievedElement
from gridsight.storage.db import get_engine

if TYPE_CHECKING:
    from collections.abc import Iterable

    from sqlalchemy import RowMapping
    from sqlalchemy.engine import Engine

# Matches technical codes like INV-01, STR-12, INC-104, FIG-04, P05-TAB01-R02.
TECH_IDENTIFIER_PATTERN = re.compile(
    r"\b(?:[A-Z0-9]{1,6}(?:-[A-Z0-9]+)+|[A-Z]\d{2,3})\b",
    re.IGNORECASE,
)
_SAFE_CODE = re.compile(r"^[A-Z0-9_-]{1,40}$")

EXCLUDED_TECH_IDENTIFIERS = frozenset({"IEA-PVPS"})

# Text-search configuration for `elements.content_tsvector`, matching the knowledge base's
# language (the IEA-PVPS corpus is English). The stored vectors were built with it: change it
# only together with a migration that rebuilds them (see migration 005).
FTS_CONFIG = "english"


class RevisionConflictError(ValueError):
    """Raised when ingestion would overwrite an already-active revision with different content."""


def extract_technical_identifiers(query: str) -> list[str]:
    """Extract candidate technical identifiers (codes, components, procedures) from text."""
    seen: set[str] = set()
    result: list[str] = []
    for m in TECH_IDENTIFIER_PATTERN.findall(query):
        upper_m = m.upper()
        if upper_m not in seen and upper_m not in EXCLUDED_TECH_IDENTIFIERS:
            seen.add(upper_m)
            result.append(upper_m)
    return result


def _row_to_element(r: RowMapping, score: float, match_type: MatchType) -> RetrievedElement:
    structured = r["structured_data"]
    if isinstance(structured, str):
        structured = json.loads(structured)
    return RetrievedElement(
        element_id=r["element_id"],
        revision_id=r["revision_id"],
        document_id=r["document_id"],
        page_number=r["page_number"],
        content_text=r["content_text"] or "",
        element_type=ElementType(r["element_type"]),
        score=score,
        match_type=match_type,
        content_hash_sha256=r["content_hash_sha256"],
        minio_asset_key=r["minio_asset_key"],
        access_groups=list(r["access_groups"] or []),
        equipment_type=r["equipment_type"],
        structured_data=structured or {},
    )


_ELEMENT_COLUMNS = """
    e.id, e.revision_id, e.element_id, e.element_type, e.page_number,
    e.content_text, e.structured_data, e.content_hash_sha256,
    e.minio_asset_key, e.access_groups, e.equipment_type, dr.document_id
"""


class PostgresStorageAdapter:
    """Manages documents, revisions, and elements metadata in PostgreSQL as the sole authority."""

    def __init__(self, settings: Settings | None = None, engine: Engine | None = None) -> None:
        self.settings = settings or get_settings()
        self.engine = engine or get_engine(self.settings)

    # ------------------------------------------------------------------ documents / revisions

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        """Fetch document record by document_id."""
        stmt = text(
            """
            SELECT document_id, title, document_type, equipment_family,
                   access_groups, active_revision_id, created_at, updated_at
            FROM documents WHERE document_id = :doc_id
            """
        )
        with self.engine.connect() as conn:
            row = conn.execute(stmt, {"doc_id": document_id}).mappings().first()
            return dict(row) if row else None

    def list_documents(self) -> list[dict[str, Any]]:
        """List documents with their active revision label (for UIs and APIs)."""
        stmt = text(
            """
            SELECT d.document_id, d.title, d.equipment_family, d.access_groups,
                   dr.id AS revision_id, dr.revision
            FROM documents d
            LEFT JOIN document_revisions dr ON dr.id = d.active_revision_id
            ORDER BY d.document_id
            """
        )
        with self.engine.connect() as conn:
            return [dict(r) for r in conn.execute(stmt).mappings().all()]

    def get_active_revision(self, document_id: str) -> dict[str, Any] | None:
        """Fetch the current active revision for a document."""
        stmt = text(
            """
            SELECT dr.id, dr.document_id, dr.revision, dr.status,
                   dr.file_hash_sha256, dr.minio_pdf_key, dr.validation_report,
                   dr.ingested_at, dr.activated_at
            FROM document_revisions dr
            JOIN documents d ON d.active_revision_id = dr.id
            WHERE d.document_id = :doc_id
            """
        )
        with self.engine.connect() as conn:
            row = conn.execute(stmt, {"doc_id": document_id}).mappings().first()
            return dict(row) if row else None

    def get_active_revisions(
        self,
        document_ids: list[str] | None = None,
        access_groups: list[str] | None = None,
    ) -> dict[UUID, dict[str, Any]]:
        """Resolve active revisions in ONE query, keyed by revision UUID.

        Optionally restricted to specific documents and to documents visible to access_groups.
        Each value holds document_id, revision label and the embedding model that produced its
        vectors.
        """
        clauses = ["TRUE"]
        params: dict[str, Any] = {}
        if document_ids:
            clauses.append("d.document_id = ANY(:doc_ids)")
            params["doc_ids"] = document_ids
        if access_groups is not None:
            clauses.append("d.access_groups && :groups")
            params["groups"] = access_groups
        # Only constants are interpolated into this SQL (fixed clauses / column list); every
        # value is a bound parameter. Reviewed: bandit B608 / ruff S608 are false positives.
        stmt = text(
            f"""
            SELECT dr.id, dr.document_id, dr.revision,
                   dr.validation_report->>'embedding_model' AS embedding_model
            FROM documents d
            JOIN document_revisions dr ON dr.id = d.active_revision_id
            WHERE {" AND ".join(clauses)}
            """  # noqa: S608  # nosec B608
        )
        if access_groups is not None:
            stmt = stmt.bindparams(bindparam("groups", type_=ARRAY(String)))
        with self.engine.connect() as conn:
            rows = conn.execute(stmt, params).mappings().all()
        return {UUID(str(r["id"])): dict(r) for r in rows}

    def get_active_revision_by_hash(
        self, document_id: str, file_hash: str
    ) -> dict[str, Any] | None:
        """Check if the currently active revision matches the given file hash."""
        stmt = text(
            """
            SELECT dr.id, dr.document_id, dr.revision, dr.status,
                   dr.file_hash_sha256, dr.minio_pdf_key
            FROM document_revisions dr
            JOIN documents d ON d.active_revision_id = dr.id
            WHERE d.document_id = :doc_id AND dr.file_hash_sha256 = :file_hash
            """
        )
        with self.engine.connect() as conn:
            row = (
                conn.execute(stmt, {"doc_id": document_id, "file_hash": file_hash})
                .mappings()
                .first()
            )
            return dict(row) if row else None

    def register_document(
        self,
        document_id: str,
        title: str | None = None,
        document_type: str | None = None,
        equipment_family: str | None = None,
        access_groups: list[str] | None = None,
        publisher: str | None = None,
        publication_year: int | None = None,
        topic: str | None = None,
        source_filename: str | None = None,
        source_url: str | None = None,
    ) -> None:
        """Upsert a document. Fields passed as None keep their stored value (or a default)."""
        stmt = text(
            """
            INSERT INTO documents (document_id, title, document_type, equipment_family,
                                   access_groups, publisher, publication_year, topic,
                                   source_filename, source_url)
            VALUES (:doc_id, COALESCE(:title, :doc_id), COALESCE(:doc_type, 'document'),
                    COALESCE(:family, ''),
                    COALESCE(:access_groups, ARRAY['default', 'technicians', 'supervisors']),
                    :publisher, :year, :topic, :source_filename, :source_url)
            ON CONFLICT (document_id) DO UPDATE SET
                title = COALESCE(:title, documents.title),
                document_type = COALESCE(:doc_type, documents.document_type),
                publisher = COALESCE(:publisher, documents.publisher),
                publication_year = COALESCE(:year, documents.publication_year),
                topic = COALESCE(:topic, documents.topic),
                source_filename = COALESCE(:source_filename, documents.source_filename),
                source_url = COALESCE(:source_url, documents.source_url),
                equipment_family = COALESCE(:family, documents.equipment_family),
                access_groups = COALESCE(:access_groups, documents.access_groups),
                updated_at = NOW()
            """
        ).bindparams(bindparam("access_groups", type_=ARRAY(String)))
        with self.engine.begin() as conn:
            conn.execute(
                stmt,
                {
                    "doc_id": document_id,
                    "title": title,
                    "doc_type": document_type,
                    "family": equipment_family,
                    "access_groups": access_groups,
                    "publisher": publisher,
                    "year": publication_year,
                    "topic": topic,
                    "source_filename": source_filename,
                    "source_url": source_url,
                },
            )

    def create_revision(
        self,
        document_id: str,
        revision: str,
        file_hash_sha256: str,
        minio_pdf_key: str | None = None,
    ) -> UUID:
        """Create (or reset) a revision in 'draft' status.

        An ACTIVE revision is never reset: re-ingesting different content under an active
        revision label raises RevisionConflictError (use a new revision label instead).
        Resetting a non-active revision (draft/failed/superseded) deletes its stale elements.
        """
        with self.engine.begin() as conn:
            existing = (
                conn.execute(
                    text(
                        """
                        SELECT dr.id, dr.status, (d.active_revision_id = dr.id) AS is_active
                        FROM document_revisions dr
                        JOIN documents d ON d.document_id = dr.document_id
                        WHERE dr.document_id = :doc_id AND dr.revision = :revision
                        FOR UPDATE OF dr
                        """
                    ),
                    {"doc_id": document_id, "revision": revision},
                )
                .mappings()
                .first()
            )
            if existing and existing["is_active"]:
                raise RevisionConflictError(
                    f"Revision {revision!r} of {document_id} is active with different content. "
                    "Ingest the new file under a new revision label."
                )
            if existing:
                conn.execute(
                    text("DELETE FROM elements WHERE revision_id = :rid"),
                    {"rid": existing["id"]},
                )
            result = conn.execute(
                text(
                    """
                    INSERT INTO document_revisions
                        (document_id, revision, status, file_hash_sha256, minio_pdf_key)
                    VALUES (:doc_id, :revision, 'draft', :file_hash, :pdf_key)
                    ON CONFLICT (document_id, revision) DO UPDATE SET
                        status = 'draft',
                        file_hash_sha256 = EXCLUDED.file_hash_sha256,
                        minio_pdf_key = EXCLUDED.minio_pdf_key,
                        validation_report = NULL,
                        activated_at = NULL,
                        ingested_at = NOW()
                    RETURNING id
                    """
                ),
                {
                    "doc_id": document_id,
                    "revision": revision,
                    "file_hash": file_hash_sha256,
                    "pdf_key": minio_pdf_key,
                },
            )
            return UUID(str(result.scalar_one()))

    def insert_elements(self, elements_data: list[dict[str, Any]]) -> int:
        """Insert element records associated with a revision."""
        if not elements_data:
            return 0

        stmt = text(
            """
            INSERT INTO elements (
                revision_id, element_id, element_type, page_number,
                content_text, structured_data, content_hash_sha256,
                minio_asset_key, qdrant_point_id, access_groups, equipment_type,
                content_tsvector
            )
            VALUES (
                :revision_id, :element_id, :element_type, :page_number,
                :content_text, :structured_data, :content_hash_sha256,
                :minio_asset_key, :qdrant_point_id, :access_groups, :equipment_type,
                to_tsvector(CAST(:fts_config AS regconfig), coalesce(:content_text, ''))
            )
            """
        )
        rows = [
            {
                **e,
                "structured_data": json.dumps(e.get("structured_data") or {}),
                "fts_config": FTS_CONFIG,
            }
            for e in elements_data
        ]
        with self.engine.begin() as conn:
            conn.execute(stmt, rows)
        return len(rows)

    def activate_revision(
        self,
        document_id: str,
        revision_id: UUID,
        validation_report: dict[str, Any],
    ) -> None:
        """Atomically activate the new revision and supersede the previous active revision."""
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    """
                    UPDATE document_revisions SET status = 'superseded'
                    WHERE document_id = :doc_id AND status = 'active' AND id != :new_rev_id
                    """
                ),
                {"doc_id": document_id, "new_rev_id": revision_id},
            )
            conn.execute(
                text(
                    """
                    UPDATE document_revisions
                    SET status = 'active', activated_at = NOW(), validation_report = :report
                    WHERE id = :new_rev_id
                    """
                ),
                {"new_rev_id": revision_id, "report": json.dumps(validation_report)},
            )
            conn.execute(
                text(
                    """
                    UPDATE documents SET active_revision_id = :new_rev_id, updated_at = NOW()
                    WHERE document_id = :doc_id
                    """
                ),
                {"doc_id": document_id, "new_rev_id": revision_id},
            )

    def mark_revision_failed(self, revision_id: UUID, report: dict[str, Any]) -> None:
        """Mark a revision as failed. Never touches the active revision of a document."""
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    """
                    UPDATE document_revisions dr
                    SET status = 'failed', validation_report = :report
                    WHERE dr.id = :rev_id
                      AND NOT EXISTS (
                          SELECT 1 FROM documents d WHERE d.active_revision_id = dr.id
                      )
                    """
                ),
                {"rev_id": revision_id, "report": json.dumps(report)},
            )

    def delete_elements_by_revision(self, revision_id: UUID) -> int:
        """Delete all element rows of a (non-active) revision. Used for failed-ingestion cleanup."""
        with self.engine.begin() as conn:
            res = conn.execute(
                text(
                    """
                    DELETE FROM elements e WHERE e.revision_id = :rid
                      AND NOT EXISTS (
                          SELECT 1 FROM documents d WHERE d.active_revision_id = e.revision_id
                      )
                    """
                ),
                {"rid": revision_id},
            )
            return int(res.rowcount)

    def count_elements_by_revision(self, revision_id: UUID) -> int:
        """Return total element count for a revision."""
        stmt = text("SELECT COUNT(*) FROM elements WHERE revision_id = :rev_id")
        with self.engine.connect() as conn:
            return int(conn.execute(stmt, {"rev_id": revision_id}).scalar_one())

    def get_elements_by_revision(self, revision_id: UUID) -> list[dict[str, Any]]:
        """Fetch all elements for a specific revision."""
        stmt = text(
            """
            SELECT id, revision_id, element_id, element_type, page_number,
                   content_text, structured_data, content_hash_sha256,
                   minio_asset_key, qdrant_point_id, access_groups, equipment_type
            FROM elements WHERE revision_id = :rev_id
            ORDER BY page_number, element_id
            """
        )
        with self.engine.connect() as conn:
            rows = conn.execute(stmt, {"rev_id": revision_id}).mappings().all()
            return [dict(r) for r in rows]

    def get_elements_by_ids(
        self, element_ids: Iterable[str], revision_ids: Iterable[UUID]
    ) -> list[dict[str, Any]]:
        """Fetch elements (case-insensitive IDs) within the given revisions, with document_id."""
        upper_ids = [eid.upper() for eid in element_ids]
        rev_ids = list(revision_ids)
        if not upper_ids or not rev_ids:
            return []
        stmt = text(
            """
            SELECT e.element_id, e.revision_id, e.page_number, e.content_text,
                   e.structured_data, dr.document_id, dr.revision
            FROM elements e
            JOIN document_revisions dr ON dr.id = e.revision_id
            WHERE e.revision_id = ANY(:rev_ids) AND UPPER(e.element_id) = ANY(:ids)
            """
        ).bindparams(bindparam("rev_ids", type_=ARRAY(PG_UUID(as_uuid=True))))
        with self.engine.connect() as conn:
            rows = conn.execute(stmt, {"rev_ids": rev_ids, "ids": upper_ids}).mappings().all()
            return [dict(r) for r in rows]

    def find_asset_key(
        self, revision_ids: list[UUID], element_id: str, access_groups: list[str]
    ) -> str | None:
        """MinIO key of an element's figure, if it is in these revisions and visible to the groups."""
        if not revision_ids or not access_groups:
            return None
        stmt = text(
            """
            SELECT minio_asset_key FROM elements
            WHERE revision_id = ANY(:rev_ids) AND element_id = :eid
              AND access_groups && :groups AND minio_asset_key IS NOT NULL
            """
        ).bindparams(
            bindparam("rev_ids", type_=ARRAY(PG_UUID(as_uuid=True))),
            bindparam("groups", type_=ARRAY(String)),
        )
        with self.engine.connect() as conn:
            key = conn.execute(
                stmt, {"rev_ids": revision_ids, "eid": element_id, "groups": access_groups}
            ).scalar()
        return str(key) if key else None

    # ------------------------------------------------------------------ search

    def search_lexical(
        self,
        query: str,
        revision_ids: list[UUID],
        access_groups: list[str],
        limit: int = 10,
    ) -> list[RetrievedElement]:
        """Full-text search (stemmed terms OR-ed, ranked by ts_rank) over active revisions."""
        if not access_groups or not query.strip() or not revision_ids:
            return []

        # Only constants are interpolated into this SQL (fixed clauses / column list); every
        # value is a bound parameter. Reviewed: bandit B608 / ruff S608 are false positives.
        stmt = text(
            f"""
            SELECT {_ELEMENT_COLUMNS},
                   ts_rank(e.content_tsvector, q.tsq) AS rank_score
            FROM elements e
            JOIN document_revisions dr ON dr.id = e.revision_id
            -- OR semantics: any stemmed query term matches; ts_rank rewards rows matching more.
            CROSS JOIN LATERAL (
                SELECT NULLIF(
                           replace(
                               plainto_tsquery(CAST(:fts_config AS regconfig), :query)::text,
                               '&', '|'
                           ),
                           ''
                       )::tsquery AS tsq
            ) q
            WHERE e.revision_id = ANY(:rev_ids)
              AND e.access_groups && :access_groups
              AND e.content_tsvector @@ q.tsq
            ORDER BY rank_score DESC, e.page_number, e.element_id
            LIMIT :limit
            """  # noqa: S608  # nosec B608
        ).bindparams(
            bindparam("access_groups", type_=ARRAY(String)),
            bindparam("rev_ids", type_=ARRAY(PG_UUID(as_uuid=True))),
        )
        params = {
            "query": query,
            "fts_config": FTS_CONFIG,
            "rev_ids": revision_ids,
            "access_groups": access_groups,
            "limit": limit,
        }
        with self.engine.connect() as conn:
            rows = conn.execute(stmt, params).mappings().all()
        return [_row_to_element(r, float(r["rank_score"]), MatchType.FTS) for r in rows]

    def search_exact_identifiers(
        self,
        identifiers: list[str],
        revision_ids: list[UUID],
        access_groups: list[str],
        limit: int = 10,
    ) -> list[RetrievedElement]:
        """Retrieve elements with exact matches on technical codes and identifiers."""
        if not access_groups or not identifiers or not revision_ids:
            return []

        # Only strictly-shaped codes reach the regex: prevents regex injection / ReDoS.
        codes = [c for c in (i.strip().upper() for i in identifiers) if _SAFE_CODE.match(c)]
        if not codes:
            return []
        regex_pattern = "[[:<:]](" + "|".join(codes) + ")[[:>:]]"

        # Only constants are interpolated into this SQL (fixed clauses / column list); every
        # value is a bound parameter. Reviewed: bandit B608 / ruff S608 are false positives.
        stmt = text(
            f"""
            SELECT {_ELEMENT_COLUMNS},
                   CASE
                       WHEN UPPER(e.element_id) = ANY(:codes) THEN 2.0
                       WHEN e.content_text ~* :regex_pattern THEN 1.5
                       ELSE 1.0
                   END AS match_score
            FROM elements e
            JOIN document_revisions dr ON dr.id = e.revision_id
            WHERE e.revision_id = ANY(:rev_ids)
              AND e.access_groups && :access_groups
              AND (
                  UPPER(e.element_id) = ANY(:codes)
                  OR e.content_text ~* :regex_pattern
                  OR e.structured_data::text ~* :regex_pattern
              )
            ORDER BY match_score DESC, e.page_number, e.element_id
            LIMIT :limit
            """  # noqa: S608  # nosec B608
        ).bindparams(
            bindparam("access_groups", type_=ARRAY(String)),
            bindparam("rev_ids", type_=ARRAY(PG_UUID(as_uuid=True))),
        )
        params = {
            "codes": codes,
            "regex_pattern": regex_pattern,
            "rev_ids": revision_ids,
            "access_groups": access_groups,
            "limit": limit,
        }
        with self.engine.connect() as conn:
            rows = conn.execute(stmt, params).mappings().all()
        return [_row_to_element(r, float(r["match_score"]), MatchType.EXACT_CODE) for r in rows]

    def revalidate_elements(
        self,
        candidates: list[RetrievedElement],
        active_revision_ids: Iterable[UUID] | UUID,
        authorized_access_groups: list[str] | None = None,
    ) -> list[RetrievedElement]:
        """Revalidate candidates against PostgreSQL in ONE query.

        Discards any candidate that:
        1. Does not belong to one of the active revisions.
        2. Has a mismatched content_hash_sha256 or page_number.
        3. Is not visible to authorized_access_groups (PostgreSQL groups are authoritative).
        """
        if not candidates:
            return []
        active = (
            {active_revision_ids}
            if isinstance(active_revision_ids, UUID)
            else set(active_revision_ids)
        )
        scoped = [c for c in candidates if c.revision_id in active]
        if not scoped:
            return []

        stmt = text(
            """
            SELECT e.element_id, e.revision_id, e.page_number,
                   e.content_hash_sha256, e.access_groups
            FROM elements e
            WHERE e.revision_id = ANY(:rev_ids) AND e.element_id = ANY(:element_ids)
            """
        ).bindparams(bindparam("rev_ids", type_=ARRAY(PG_UUID(as_uuid=True))))
        with self.engine.connect() as conn:
            rows = (
                conn.execute(
                    stmt,
                    {
                        "rev_ids": list({c.revision_id for c in scoped}),
                        "element_ids": [c.element_id for c in scoped],
                    },
                )
                .mappings()
                .all()
            )
        pg_lookup = {(UUID(str(r["revision_id"])), r["element_id"]): r for r in rows}

        revalidated: list[RetrievedElement] = []
        for cand in scoped:
            pg_el = pg_lookup.get((cand.revision_id, cand.element_id))
            if not pg_el:
                continue
            if pg_el["content_hash_sha256"] != cand.content_hash_sha256:
                continue
            if pg_el["page_number"] != cand.page_number:
                continue
            if authorized_access_groups is not None and not set(
                pg_el["access_groups"] or []
            ).intersection(authorized_access_groups):
                continue
            revalidated.append(cand)
        return revalidated
