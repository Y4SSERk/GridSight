"""Indexes for login lockout checks and retention purges.

Revision ID: 003
Revises: 002
Create Date: 2026-11-29

- audit_log: partial index used to count recent LOGIN_FAILED events per username.
- sessions / approvals: expiry indexes so periodic purges stay cheap as tables grow.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from alembic import op

if TYPE_CHECKING:
    from collections.abc import Sequence

revision: str = "003"
down_revision: str | None = "002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        "CREATE INDEX ix_audit_login_failed ON audit_log (resource_id, event_time) "
        "WHERE action = 'LOGIN_FAILED'"
    )
    op.create_index("ix_sessions_expires_at", "sessions", ["expires_at"])
    op.create_index("ix_approvals_expires_at", "approvals", ["expires_at"])


def downgrade() -> None:
    op.drop_index("ix_approvals_expires_at", table_name="approvals")
    op.drop_index("ix_sessions_expires_at", table_name="sessions")
    op.execute("DROP INDEX IF EXISTS ix_audit_login_failed")
