"""Retention purge: keeps tables, vectors and object storage from growing without bound.

Run periodically (e.g. nightly cron / scheduled task):  uv run gridsight purge

- sessions: expired rows.
- approvals: expired or consumed rows older than one day that no ticket references
  (tickets keep their approval link for traceability).
- audit_log: rows older than `audit_retention_days`.
- telegram_link_codes: expired codes.
- revisions: for FAILED revisions, DRAFT revisions older than one day (their ingestion was killed
  before it could clean up) and SUPERSEDED revisions beyond the most recent
  `superseded_revisions_kept` per document, delete their Qdrant points, MinIO assets and element
  rows. The revision row itself is kept (marked `purged_at`) as a lightweight history.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import text

from gridsight.config import Settings, get_settings
from gridsight.storage.db import get_engine
from gridsight.storage.minio import MinIOStorageAdapter
from gridsight.storage.postgres import PostgresStorageAdapter
from gridsight.storage.qdrant import QdrantStorageAdapter

if TYPE_CHECKING:
    from sqlalchemy.engine import Connection

logger = logging.getLogger(__name__)


def _purge_tables(conn: Connection, retention_days: int) -> dict[str, int]:
    def count(sql: str, **params: int) -> int:
        return int(conn.execute(text(sql), params).rowcount)

    return {
        "sessions": count("DELETE FROM sessions WHERE expires_at < NOW()"),
        "approvals": count(
            """
            DELETE FROM approvals a
            WHERE (a.consumed OR a.expires_at < NOW())
              AND a.created_at < NOW() - INTERVAL '1 day'
              AND NOT EXISTS (SELECT 1 FROM tickets t WHERE t.approval_id = a.id)
            """
        ),
        "audit_log": count(
            "DELETE FROM audit_log WHERE event_time < NOW() - make_interval(days => :d)",
            d=retention_days,
        ),
        "telegram_link_codes": count("DELETE FROM telegram_link_codes WHERE expires_at < NOW()"),
    }


def _revisions_to_purge(
    conn: Connection, keep: int, document_ids: list[str] | None
) -> list[tuple[UUID, str, str]]:
    rows = conn.execute(
        text(
            """
            SELECT id, document_id, revision FROM (
                SELECT dr.id, dr.document_id, dr.revision, dr.status,
                       ROW_NUMBER() OVER (
                           PARTITION BY dr.document_id, dr.status
                           ORDER BY COALESCE(dr.activated_at, dr.ingested_at) DESC
                       ) AS rn
                FROM document_revisions dr
                JOIN documents d ON d.document_id = dr.document_id
                WHERE dr.id IS DISTINCT FROM d.active_revision_id
                  AND (dr.status IN ('failed', 'superseded')
                       OR (dr.status = 'draft' AND dr.ingested_at < NOW() - INTERVAL '1 day'))
                  AND (dr.validation_report IS NULL OR NOT dr.validation_report ? 'purged_at')
                  AND (CAST(:docs AS varchar[]) IS NULL OR dr.document_id = ANY(:docs))
            ) ranked
            WHERE status <> 'superseded' OR rn > :keep
            """
        ),
        {"keep": keep, "docs": document_ids},
    ).all()
    return [(UUID(str(r[0])), str(r[1]), str(r[2])) for r in rows]


def purge(
    settings: Settings | None = None,
    document_ids: list[str] | None = None,
    include_tables: bool = True,
) -> dict[str, int]:
    """Apply the retention policy once; returns the number of purged items per category.

    `document_ids` limits the revision purge to those documents; `include_tables=False` skips
    the sessions/approvals/audit purge (both used to scope tests).
    """
    cfg = settings or get_settings()
    # The owner: the runtime role cannot delete audit records (append-only).
    pg = PostgresStorageAdapter(cfg, engine=get_engine(cfg, owner=True))
    qdrant = QdrantStorageAdapter(cfg)
    minio = MinIOStorageAdapter(cfg)

    with pg.engine.begin() as conn:
        report = _purge_tables(conn, cfg.audit_retention_days) if include_tables else {}
        revisions = _revisions_to_purge(conn, cfg.superseded_revisions_kept, document_ids)

    purged_elements = 0
    for rev_id, doc_id, label in revisions:
        qdrant.delete_revision_everywhere(rev_id)
        for prefix in (f"figures/{doc_id}/{label}/", f"originals/{doc_id}/{label}/"):
            try:
                minio.delete_objects_by_prefix(prefix)
            except Exception:
                logger.exception("MinIO purge failed for %s", prefix)
        purged_elements += pg.delete_elements_by_revision(rev_id)
        with pg.engine.begin() as conn:
            conn.execute(
                text(
                    """
                    UPDATE document_revisions
                    SET validation_report = COALESCE(validation_report, '{}'::jsonb)
                        || jsonb_build_object('purged_at', NOW())
                    WHERE id = :id
                    """
                ),
                {"id": rev_id},
            )
    report["revisions"] = len(revisions)
    report["elements"] = purged_elements
    return report
