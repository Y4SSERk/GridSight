"""Rebuild the full-text vectors with the English text-search configuration.

Revision ID: 005
Revises: 004
Create Date: 2026-12-13

The knowledge base (IEA-PVPS reports, EL field guide) is English, but `content_tsvector` was
built with the French configuration: French stemming and stopwords mangled English terms and
weakened the lexical retrieval channel. The vectors are recomputed from `content_text` with
`english`, which `PostgresStorageAdapter` now uses (`FTS_CONFIG`) both to index and to query.
The GIN index is on the column, so it is kept and updated in place.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from alembic import op

if TYPE_CHECKING:
    from collections.abc import Sequence

revision: str = "005"
down_revision: str | None = "004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        "UPDATE elements SET content_tsvector = to_tsvector('english', coalesce(content_text, ''))"
    )


def downgrade() -> None:
    op.execute(
        "UPDATE elements SET content_tsvector = to_tsvector('french', coalesce(content_text, ''))"
    )
