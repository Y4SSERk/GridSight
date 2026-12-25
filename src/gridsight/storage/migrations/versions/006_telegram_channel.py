"""Telegram channel: linked Telegram accounts and one-time link codes.

Revision ID: 006
Revises: 005
Create Date: 2026-12-14

No Telegram user id is stored: it is kept only as an HMAC-SHA256 digest (`sender_digest`),
enough to recognise a linked sender, useless to anyone reading the table. Link codes are kept
as digests too, single-use and short-lived (expired ones are purged).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import UUID

if TYPE_CHECKING:
    from collections.abc import Sequence

revision: str = "006"
down_revision: str | None = "005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _created_at() -> sa.Column[Any]:
    return sa.Column(
        "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")
    )


def _user_fk() -> sa.Column[Any]:
    return sa.Column(
        "user_id",
        UUID(as_uuid=True),
        sa.ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )


def upgrade() -> None:
    op.create_table(
        "telegram_links",
        sa.Column("sender_digest", sa.String(64), primary_key=True),
        _user_fk(),
        # Equipment the sender's questions are about ("/equipment INV-01"); empty for none.
        sa.Column("equipment_id", sa.String(100), nullable=False, server_default=""),
        _created_at(),
    )
    op.create_index("ix_telegram_links_user_id", "telegram_links", ["user_id"])

    op.create_table(
        "telegram_link_codes",
        sa.Column("code_digest", sa.String(64), primary_key=True),
        _user_fk(),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        _created_at(),
    )
    op.create_index("ix_telegram_link_codes_user_id", "telegram_link_codes", ["user_id"])


def downgrade() -> None:
    op.drop_table("telegram_link_codes")
    op.drop_table("telegram_links")
