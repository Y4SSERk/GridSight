"""Bibliographic and provenance metadata on documents.

Revision ID: 004
Revises: 003
Create Date: 2026-12-01

Additive and nullable: existing rows are untouched. Page-level traceability stays on
`elements.page_number`; the file hash and object key stay on `document_revisions`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import sqlalchemy as sa
from alembic import op

if TYPE_CHECKING:
    from collections.abc import Sequence

revision: str = "004"
down_revision: str | None = "003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_COLUMNS = (
    ("publisher", sa.String(255)),
    ("publication_year", sa.Integer()),
    ("topic", sa.String(255)),
    ("source_filename", sa.String(500)),
    ("source_url", sa.String(1000)),
)


def upgrade() -> None:
    for name, type_ in _COLUMNS:
        op.add_column("documents", sa.Column(name, type_, nullable=True))
    op.create_check_constraint(
        "ck_documents_publication_year",
        "documents",
        "publication_year IS NULL OR publication_year BETWEEN 1900 AND 2100",
    )


def downgrade() -> None:
    op.drop_constraint("ck_documents_publication_year", "documents", type_="check")
    for name, _ in reversed(_COLUMNS):
        op.drop_column("documents", name)
