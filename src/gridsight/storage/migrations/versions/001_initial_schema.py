"""Initial complete relational schema

Revision ID: 001
Revises: None
Create Date: 2026-11-22

Creates the full GridSight relational schema per §4.1 of the engineering
blueprint.  All tables are defined in M0 to establish a stable relational
foundation; application code that populates them is built in later milestones.

Tables created:
  - users
  - sessions
  - equipment
  - user_equipment_access
  - documents
  - document_revisions
  - elements
  - intervention_history
  - tickets
  - approvals
  - audit_log

Seed data:
  - Test users (tech-01 technician, super-01 supervisor)
  (No equipment, access or history records: those are site data, not schema.)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID

if TYPE_CHECKING:
    from collections.abc import Sequence

# revision identifiers, used by Alembic.
revision: str = "001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # ---- users ----
    op.create_table(
        "users",
        sa.Column(
            "id", UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")
        ),
        sa.Column("username", sa.String(100), nullable=False, unique=True),
        sa.Column("full_name", sa.String(255), nullable=False),
        sa.Column("password_hash", sa.String(255), nullable=False),
        sa.Column("role", sa.String(50), nullable=False, server_default="technician"),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )

    # ---- sessions ----
    op.create_table(
        "sessions",
        sa.Column(
            "session_id",
            UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "user_id",
            UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("session_token_hash", sa.String(255), nullable=False, unique=True),
        sa.Column(
            "access_groups",
            ARRAY(sa.String),
            nullable=False,
            server_default=sa.text("ARRAY[]::varchar[]"),
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.create_index("ix_sessions_user_id", "sessions", ["user_id"])

    # ---- equipment ----
    op.create_table(
        "equipment",
        sa.Column("equipment_id", sa.String(100), primary_key=True),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("model", sa.String(255), nullable=False),
        sa.Column("site", sa.String(255), nullable=False),
        sa.Column("status", sa.String(50), nullable=False, server_default="operational"),
    )

    # ---- user_equipment_access ----
    op.create_table(
        "user_equipment_access",
        sa.Column(
            "id", UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")
        ),
        sa.Column(
            "user_id",
            UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "equipment_id",
            sa.String(100),
            sa.ForeignKey("equipment.equipment_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("role", sa.String(50), nullable=False),
        sa.Column(
            "permissions",
            ARRAY(sa.String),
            nullable=False,
            server_default=sa.text("ARRAY['read']::varchar[]"),
        ),
    )
    op.create_index("ix_user_equipment_access_user_id", "user_equipment_access", ["user_id"])
    op.create_unique_constraint(
        "uq_user_equipment", "user_equipment_access", ["user_id", "equipment_id"]
    )

    # ---- documents ----
    op.create_table(
        "documents",
        sa.Column("document_id", sa.String(100), primary_key=True),
        sa.Column("title", sa.String(500), nullable=False),
        sa.Column("document_type", sa.String(50), nullable=False),
        sa.Column("equipment_family", sa.String(100), nullable=False),
        sa.Column(
            "access_groups",
            ARRAY(sa.String),
            nullable=False,
            server_default=sa.text("ARRAY['default']::varchar[]"),
        ),
        sa.Column(
            "active_revision_id", UUID(as_uuid=True), nullable=True
        ),  # FK added after document_revisions
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )

    # ---- document_revisions ----
    op.create_table(
        "document_revisions",
        sa.Column(
            "id", UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")
        ),
        sa.Column(
            "document_id",
            sa.String(100),
            sa.ForeignKey("documents.document_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("revision", sa.String(50), nullable=False),
        sa.Column("status", sa.String(50), nullable=False, server_default="draft"),
        sa.Column("file_hash_sha256", sa.String(64), nullable=True),
        sa.Column("minio_pdf_key", sa.String(500), nullable=True),
        sa.Column("validation_report", JSONB, nullable=True),
        sa.Column(
            "ingested_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("activated_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_document_revisions_document_id", "document_revisions", ["document_id"])
    op.create_unique_constraint(
        "uq_doc_revision", "document_revisions", ["document_id", "revision"]
    )

    # Now add the FK from documents.active_revision_id -> document_revisions.id
    op.create_foreign_key(
        "fk_documents_active_revision",
        "documents",
        "document_revisions",
        ["active_revision_id"],
        ["id"],
        ondelete="SET NULL",
    )

    # ---- elements ----
    op.create_table(
        "elements",
        sa.Column(
            "id", UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")
        ),
        sa.Column(
            "revision_id",
            UUID(as_uuid=True),
            sa.ForeignKey("document_revisions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("element_id", sa.String(100), nullable=False),
        sa.Column("element_type", sa.String(50), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=False),
        sa.Column("content_text", sa.Text(), nullable=True),
        sa.Column("structured_data", JSONB, nullable=True),
        sa.Column("content_hash_sha256", sa.String(64), nullable=False),
        sa.Column("minio_asset_key", sa.String(500), nullable=True),
        sa.Column("qdrant_point_id", UUID(as_uuid=True), nullable=True),
        sa.Column(
            "access_groups",
            ARRAY(sa.String),
            nullable=False,
            server_default=sa.text("ARRAY['default']::varchar[]"),
        ),
        sa.Column("equipment_type", sa.String(100), nullable=True),
    )
    op.create_index("ix_elements_revision_id", "elements", ["revision_id"])
    op.create_index("ix_elements_element_id", "elements", ["element_id"])

    # Add tsvector column and GIN index for French full-text search
    op.execute("ALTER TABLE elements ADD COLUMN content_tsvector tsvector")
    op.execute("CREATE INDEX ix_elements_content_tsvector ON elements USING GIN (content_tsvector)")

    # ---- intervention_history ----
    op.create_table(
        "intervention_history",
        sa.Column(
            "id", UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")
        ),
        sa.Column("ticket_id", sa.String(50), nullable=False, unique=True),
        sa.Column(
            "equipment_id",
            sa.String(100),
            sa.ForeignKey("equipment.equipment_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("event_date", sa.Date(), nullable=False),
        sa.Column("observation", sa.Text(), nullable=False),
        sa.Column("status", sa.String(50), nullable=False, server_default="resolved"),
    )
    op.create_index(
        "ix_intervention_history_equipment_id", "intervention_history", ["equipment_id"]
    )

    # ---- approvals ----
    op.create_table(
        "approvals",
        sa.Column(
            "id", UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")
        ),
        sa.Column(
            "user_id",
            UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "equipment_id",
            sa.String(100),
            sa.ForeignKey("equipment.equipment_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("action", sa.String(50), nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("hmac_signature", sa.String(255), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("consumed", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("consumed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )

    # ---- tickets ----
    op.create_table(
        "tickets",
        sa.Column(
            "id", UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")
        ),
        sa.Column(
            "equipment_id",
            sa.String(100),
            sa.ForeignKey("equipment.equipment_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "created_by",
            UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("title", sa.String(500), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column("status", sa.String(50), nullable=False, server_default="created"),
        sa.Column("idempotency_hash", sa.String(64), nullable=False, unique=True),
        sa.Column(
            "approval_id",
            UUID(as_uuid=True),
            sa.ForeignKey("approvals.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.create_index("ix_tickets_equipment_id", "tickets", ["equipment_id"])

    # ---- audit_log ----
    op.create_table(
        "audit_log",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column(
            "event_time",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("user_id", UUID(as_uuid=True), nullable=True),
        sa.Column("action", sa.String(100), nullable=False),
        sa.Column("resource_type", sa.String(100), nullable=True),
        sa.Column("resource_id", sa.String(255), nullable=True),
        sa.Column("details", JSONB, nullable=True),
        sa.Column("ip_address", sa.String(45), nullable=True),
    )
    op.create_index("ix_audit_log_event_time", "audit_log", ["event_time"])
    op.create_index("ix_audit_log_user_id", "audit_log", ["user_id"])

    # ========================================================================
    # Seed Data
    # ========================================================================

    # --- Users (password_hash is bcrypt placeholder — not for production auth) ---
    op.execute(
        sa.text(
            """
            INSERT INTO users (id, username, full_name, password_hash, role)
            VALUES
                ('a0000000-0000-0000-0000-000000000001'::uuid, 'tech-01', 'Marie Dupont', '$2b$12$placeholder_hash_tech01', 'technician'),
                ('a0000000-0000-0000-0000-000000000002'::uuid, 'super-01', 'Jean Martin', '$2b$12$placeholder_hash_super01', 'supervisor')
            ON CONFLICT (username) DO NOTHING
            """
        )
    )


def downgrade() -> None:
    op.drop_table("audit_log")
    op.drop_table("tickets")
    op.drop_table("approvals")
    op.drop_table("intervention_history")
    op.execute("DROP INDEX IF EXISTS ix_elements_content_tsvector")
    op.drop_table("elements")
    op.drop_constraint("fk_documents_active_revision", "documents", type_="foreignkey")
    op.drop_table("document_revisions")
    op.drop_table("documents")
    op.drop_table("user_equipment_access")
    op.drop_table("equipment")
    op.drop_table("sessions")
    op.drop_table("users")
