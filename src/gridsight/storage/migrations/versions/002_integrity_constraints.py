"""Integrity constraints for elements and tickets.

Revision ID: 002
Revises: 001
Create Date: 2026-11-28

- elements: UNIQUE (revision_id, element_id). Element IDs key deterministic Qdrant
  point IDs, so duplicates within a revision must be impossible.
- tickets: idempotency is enforced only among non-closed tickets, so the same issue can
  be reported again once the previous ticket has been closed.
- document_revisions: lookup index on (document_id, status).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from alembic import op

if TYPE_CHECKING:
    from collections.abc import Sequence

revision: str = "002"
down_revision: str | None = "001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Remove pre-existing duplicates (keep one row per key) before adding the constraint.
    op.execute(
        """
        DELETE FROM elements a
        USING elements b
        WHERE a.revision_id = b.revision_id
          AND a.element_id = b.element_id
          AND a.ctid > b.ctid
        """
    )
    op.create_unique_constraint(
        "uq_elements_revision_element", "elements", ["revision_id", "element_id"]
    )

    op.execute("ALTER TABLE tickets DROP CONSTRAINT IF EXISTS tickets_idempotency_hash_key")
    op.execute(
        "CREATE UNIQUE INDEX uq_tickets_open_idempotency ON tickets (idempotency_hash) "
        "WHERE status <> 'closed'"
    )

    op.create_index(
        "ix_document_revisions_doc_status", "document_revisions", ["document_id", "status"]
    )


def downgrade() -> None:
    op.drop_index("ix_document_revisions_doc_status", table_name="document_revisions")
    op.execute("DROP INDEX IF EXISTS uq_tickets_open_idempotency")
    op.create_unique_constraint("tickets_idempotency_hash_key", "tickets", ["idempotency_hash"])
    op.drop_constraint("uq_elements_revision_element", "elements", type_="unique")
