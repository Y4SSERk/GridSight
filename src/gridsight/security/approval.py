"""Human-in-the-loop approval tokens and ticket idempotency.

Protocol:
1. A proposal creates an approval row and returns a random single-use token to the
   requesting user only. The database stores HMAC-SHA256(secret, approval_id|content_hash|token):
   a database leak reveals no usable token, and the digest binds the token to the exact ticket
   content (equipment, title, description).
2. Creation re-computes the digest from the submitted content + token and consumes the
   approval in the SAME transaction as the ticket insert (no consumed-but-not-created state).
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import text

from gridsight.config import Settings, get_settings
from gridsight.storage.db import get_engine

if TYPE_CHECKING:
    from sqlalchemy.engine import Connection, Engine


def compute_content_hash(equipment_id: str, title: str, description: str) -> str:
    """Deterministic SHA-256 of the proposed ticket content."""
    payload = f"{equipment_id.strip().upper()}|{title.strip()}|{description.strip()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_idempotency_hash(equipment_id: str, title: str, content_hash: str) -> str:
    """Deterministic idempotency key: one open ticket per identical content and equipment."""
    payload = f"{equipment_id.strip().upper()}|{title.strip()}|{content_hash}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sign_approval_token(secret_key: str, approval_id: UUID, content_hash: str, token: str) -> str:
    """HMAC-SHA256 digest binding a token to one approval and one exact ticket content."""
    message = f"{approval_id}|{content_hash}|{token}"
    return hmac.new(secret_key.encode(), message.encode(), hashlib.sha256).hexdigest()


class ApprovalManager:
    """Issues approval tokens and atomically verifies/consumes them."""

    def __init__(self, settings: Settings | None = None, engine: Engine | None = None) -> None:
        self.settings = settings or get_settings()
        self.engine = engine or get_engine(self.settings)
        self.secret_key = self.settings.approval_secret_key

    def create_approval_request(
        self,
        user_id: UUID,
        equipment_id: str,
        action: str,
        title: str,
        description: str,
        ttl_seconds: int = 300,
    ) -> tuple[UUID, str]:
        """Create an approval request. Returns (approval_id, token); the token is never stored."""
        approval_id = uuid4()
        token = secrets.token_urlsafe(32)
        content_hash = compute_content_hash(equipment_id, title, description)
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO approvals (id, user_id, equipment_id, action, content_hash,
                                           hmac_signature, expires_at, consumed)
                    VALUES (:id, :user_id, :eq_id, :action, :content_hash, :digest,
                            :expires_at, false)
                    """
                ),
                {
                    "id": approval_id,
                    "user_id": user_id,
                    "eq_id": equipment_id.strip().upper(),
                    "action": action,
                    "content_hash": content_hash,
                    "digest": sign_approval_token(
                        self.secret_key, approval_id, content_hash, token
                    ),
                    "expires_at": datetime.now(UTC) + timedelta(seconds=ttl_seconds),
                },
            )
        return approval_id, token

    def consume_in_transaction(
        self,
        conn: Connection,
        approval_id: UUID,
        token: str,
        user_id: UUID,
        equipment_id: str,
        action: str,
        title: str,
        description: str,
    ) -> bool:
        """Verify and consume an approval inside the caller's transaction (row-locked).

        If the caller's transaction rolls back, the approval stays unconsumed.
        """
        content_hash = compute_content_hash(equipment_id, title, description)
        row = (
            conn.execute(
                text(
                    """
                    SELECT user_id, equipment_id, action, content_hash, hmac_signature,
                           expires_at > NOW() AS is_live, consumed
                    FROM approvals WHERE id = :id FOR UPDATE
                    """
                ),
                {"id": approval_id},
            )
            .mappings()
            .first()
        )
        if (
            not row
            or row["consumed"]
            or not row["is_live"]
            or row["user_id"] != user_id
            or row["equipment_id"] != equipment_id.strip().upper()
            or row["action"] != action
            or row["content_hash"] != content_hash
        ):
            return False
        expected = sign_approval_token(self.secret_key, approval_id, content_hash, token)
        if not hmac.compare_digest(row["hmac_signature"], expected):
            return False
        res = conn.execute(
            text(
                "UPDATE approvals SET consumed = true, consumed_at = NOW() "
                "WHERE id = :id AND consumed = false"
            ),
            {"id": approval_id},
        )
        return res.rowcount == 1
