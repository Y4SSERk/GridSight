"""FastMCP maintenance tools server for GridSight.

Exposes exactly 3 tools (AGENTS.md):
1. get_equipment_history
2. get_open_tickets
3. create_ticket (requires a human approval token; atomic and idempotent)

External MCP clients authenticate with a GridSight session token (from POST /auth/login);
the caller identity is NEVER taken from a tool argument. The token is read from the server's
environment (MCP_SESSION_TOKEN, set in the MCP client's server configuration) and is not a
tool argument at all: arguments pass through the model's context and the MCP client's logs,
where a token could leak or be supplied by injected text. In-process callers (API, workflow)
use `MaintenanceMCPService` directly after authenticating the user themselves.

Run:  uv run gridsight mcp      (stdio transport)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from fastmcp import FastMCP
from sqlalchemy import text

from gridsight.config import Settings, get_settings
from gridsight.security.approval import (
    ApprovalManager,
    compute_content_hash,
    compute_idempotency_hash,
)
from gridsight.security.auth import AuthError, AuthService, Principal, audit
from gridsight.storage.db import get_engine

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine

mcp = FastMCP("GridSight-MCP-Tools")


class _ConcurrentDuplicateError(Exception):
    """Raised inside the transaction to roll back an approval consumed by a losing race."""


def _jsonable(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in row.items():
        if isinstance(v, UUID):
            out[k] = str(v)
        elif hasattr(v, "isoformat"):
            out[k] = v.isoformat()
        else:
            out[k] = v
    return out


class MaintenanceMCPService:
    """Service backend for MCP tools: read-only history/tickets and approved ticket creation."""

    def __init__(
        self,
        settings: Settings | None = None,
        engine: Engine | None = None,
        approval_manager: ApprovalManager | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.engine = engine or get_engine(self.settings)
        self.approval_manager = approval_manager or ApprovalManager(
            settings=self.settings, engine=self.engine
        )

    def get_equipment_history(self, equipment_id: str) -> list[dict[str, Any]]:
        """Past maintenance interventions for a piece of equipment, newest first."""
        stmt = text(
            """
            SELECT id, ticket_id, equipment_id, event_date, observation, status
            FROM intervention_history WHERE equipment_id = :eq_id
            ORDER BY event_date DESC
            """
        )
        with self.engine.connect() as conn:
            rows = conn.execute(stmt, {"eq_id": equipment_id.strip().upper()}).mappings().all()
        return [{**_jsonable(dict(r)), "citation": f"[HIST: {r['ticket_id']}]"} for r in rows]

    def get_open_tickets(self, equipment_id: str) -> list[dict[str, Any]]:
        """All non-closed tickets for an equipment, newest first."""
        stmt = text(
            """
            SELECT id, equipment_id, created_by, title, description, status,
                   idempotency_hash, approval_id, created_at
            FROM tickets WHERE equipment_id = :eq_id AND status <> 'closed'
            ORDER BY created_at DESC
            """
        )
        with self.engine.connect() as conn:
            rows = conn.execute(stmt, {"eq_id": equipment_id.strip().upper()}).mappings().all()
        return [{**_jsonable(dict(r)), "citation": f"[TICKET: {r['id']}]"} for r in rows]

    def create_ticket(
        self,
        equipment_id: str,
        title: str,
        description: str,
        approval_token: str,
        approval_id: str | UUID,
        user_id: str | UUID,
    ) -> dict[str, Any]:
        """Create a ticket with a verified approval, atomically and idempotently.

        Approval consumption, ticket insert and audit record share ONE transaction. A duplicate
        of an open ticket returns it unchanged and leaves the approval unconsumed.
        """
        eq_id = equipment_id.strip().upper()
        u_id = UUID(str(user_id))
        try:
            appr_id = UUID(str(approval_id))
        except ValueError:
            with self.engine.begin() as conn:
                audit(conn, u_id, "TICKET_APPROVAL_REJECTED", "approval", str(approval_id)[:64])
            return {"status_code": "rejected", "error": "Malformed approval id."}
        title, description = title.strip(), description.strip()
        content_hash = compute_content_hash(eq_id, title, description)
        idemp_hash = compute_idempotency_hash(eq_id, title, content_hash)

        try:
            return self._create_ticket_tx(
                eq_id, title, description, approval_token, appr_id, u_id, content_hash, idemp_hash
            )
        except _ConcurrentDuplicateError:
            return {"status_code": "already_exists", "idempotency_hash": idemp_hash}

    def _create_ticket_tx(
        self,
        eq_id: str,
        title: str,
        description: str,
        approval_token: str,
        appr_id: UUID,
        u_id: UUID,
        content_hash: str,
        idemp_hash: str,
    ) -> dict[str, Any]:
        with self.engine.begin() as conn:
            existing = (
                conn.execute(
                    text(
                        """
                        SELECT id, equipment_id, created_by, title, description, status,
                               idempotency_hash, created_at
                        FROM tickets WHERE idempotency_hash = :h AND status <> 'closed'
                        """
                    ),
                    {"h": idemp_hash},
                )
                .mappings()
                .first()
            )
            if existing:
                res = _jsonable(dict(existing))
                return {
                    **res,
                    "status_code": "already_exists",
                    "citation": f"[TICKET: {res['id']}]",
                }

            if not self.approval_manager.consume_in_transaction(
                conn, appr_id, approval_token, u_id, eq_id, "create_ticket", title, description
            ):
                audit(conn, u_id, "TICKET_APPROVAL_REJECTED", "approval", str(appr_id))
                return {
                    "status_code": "rejected",
                    "error": "Invalid, expired, or already-consumed approval token.",
                }

            new_id = uuid4()
            inserted = conn.execute(
                text(
                    """
                    INSERT INTO tickets (id, equipment_id, created_by, title, description,
                                         content_hash, status, idempotency_hash, approval_id)
                    VALUES (:id, :eq_id, :user_id, :title, :description, :content_hash,
                            'created', :idemp_hash, :appr_id)
                    ON CONFLICT (idempotency_hash) WHERE status <> 'closed' DO NOTHING
                    RETURNING id
                    """
                ),
                {
                    "id": new_id,
                    "eq_id": eq_id,
                    "user_id": u_id,
                    "title": title,
                    "description": description,
                    "content_hash": content_hash,
                    "idemp_hash": idemp_hash,
                    "appr_id": appr_id,
                },
            ).first()
            if inserted is None:
                # A concurrent request created the same open ticket: roll back the consumption.
                raise _ConcurrentDuplicateError

            audit(
                conn,
                u_id,
                "CREATE_TICKET",
                "ticket",
                str(new_id),
                {
                    "equipment_id": eq_id,
                    "idempotency_hash": idemp_hash,
                    "approval_id": str(appr_id),
                },
            )

        return {
            "status_code": "created",
            "id": str(new_id),
            "equipment_id": eq_id,
            "created_by": str(u_id),
            "title": title,
            "description": description,
            "status": "created",
            "citation": f"[TICKET: {new_id}]",
            "idempotency_hash": idemp_hash,
        }


# ---------------------------------------------------------------------------- MCP tools
# Lazily initialised so importing this module never opens a database connection.
_service: MaintenanceMCPService | None = None
_auth: AuthService | None = None


def _services() -> tuple[MaintenanceMCPService, AuthService]:
    global _service, _auth
    if _service is None or _auth is None:
        settings = get_settings()
        _service = MaintenanceMCPService(settings)
        _auth = AuthService(settings)
    return _service, _auth


def _authorize(equipment_id: str, permission: str) -> Principal:
    service, auth = _services()
    token = service.settings.mcp_session_token
    if not token:
        raise AuthError(
            "MCP_SESSION_TOKEN is not set: put a session token from POST /auth/login in the "
            "MCP server's environment."
        )
    principal = auth.authenticate(token)
    if not principal.can(equipment_id, permission):
        raise AuthError(f"Permission '{permission}' denied on {equipment_id}")
    return principal


@mcp.tool()
def get_equipment_history(equipment_id: str) -> list[dict[str, Any]]:
    """Historical maintenance interventions for an equipment item in the caller's scope."""
    _authorize(equipment_id, "read")
    return _services()[0].get_equipment_history(equipment_id)


@mcp.tool()
def get_open_tickets(equipment_id: str) -> list[dict[str, Any]]:
    """Open maintenance tickets currently registered for an equipment item."""
    _authorize(equipment_id, "read")
    return _services()[0].get_open_tickets(equipment_id)


@mcp.tool()
def create_ticket(
    equipment_id: str,
    title: str,
    description: str,
    approval_token: str,
    approval_id: str,
) -> dict[str, Any]:
    """Create a maintenance ticket. Requires the human approval token issued to this user."""
    principal = _authorize(equipment_id, "ticket_create")
    return _services()[0].create_ticket(
        equipment_id=equipment_id,
        title=title,
        description=description,
        approval_token=approval_token,
        approval_id=approval_id,
        user_id=principal.user_id,
    )


def main() -> None:
    """Run the MCP server over stdio."""
    mcp.run()


if __name__ == "__main__":
    main()
