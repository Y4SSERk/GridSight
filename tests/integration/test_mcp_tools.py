"""Integration tests for FastMCP maintenance tools (history, open tickets, create ticket)."""

from __future__ import annotations

from uuid import UUID, uuid4

import pytest

from gridsight.mcp.server import MaintenanceMCPService
from gridsight.security.approval import ApprovalManager

pytestmark = pytest.mark.integration

SEEDED_TECH_ID = UUID("a0000000-0000-0000-0000-000000000001")


class TestMaintenanceMCPTools:
    """Verifies FastMCP tool execution against PostgreSQL relational data."""

    def test_get_equipment_history(self, settings, pg_engine):
        """Retrieves seeded historical interventions for PV-SITE-01 with provenance citations."""
        service = MaintenanceMCPService(settings=settings, engine=pg_engine)

        history = service.get_equipment_history("PV-SITE-01")
        assert len(history) > 0

        # Pre-seeded intervention tickets include INC-104, INC-117, INC-125, INC-130
        ticket_ids = {h["ticket_id"] for h in history}
        assert "INC-104" in ticket_ids or "INC-117" in ticket_ids

        for h in history:
            assert h["equipment_id"] == "PV-SITE-01"
            assert h["citation"].startswith("[HIST: ")
            assert h["observation"] != ""

    def test_get_open_tickets(self, settings, pg_engine):
        """Retrieves currently open tickets for equipment."""
        service = MaintenanceMCPService(settings=settings, engine=pg_engine)

        tickets = service.get_open_tickets("PV-SITE-01")
        # May be empty or contain active tickets
        assert isinstance(tickets, list)
        for t in tickets:
            assert t["equipment_id"] == "PV-SITE-01"
            assert t["status"] != "closed"

    def test_create_ticket_with_hmac_approval_and_single_use(self, settings, pg_engine):
        """Ticket creation requires signed HMAC approval token and guarantees single-use."""
        approval_mgr = ApprovalManager(settings=settings, engine=pg_engine)
        service = MaintenanceMCPService(
            settings=settings, engine=pg_engine, approval_manager=approval_mgr
        )

        user_id = SEEDED_TECH_ID
        equipment_id = "PV-SITE-01"
        title = f"Alerte AL-01 : Remplacement jarretière optique FC {uuid4().hex[:8]}"
        description = "Perte de redondance constatée sur fabric A. Remplacement planifié."

        # 1. Create approval request
        appr_id, token = approval_mgr.create_approval_request(
            user_id=user_id,
            equipment_id=equipment_id,
            action="create_ticket",
            title=title,
            description=description,
            ttl_seconds=300,
        )

        # 2. Execute ticket creation with valid token
        result = service.create_ticket(
            equipment_id=equipment_id,
            title=title,
            description=description,
            approval_token=token,
            approval_id=str(appr_id),
            user_id=str(user_id),
        )

        assert result["status_code"] == "created"
        assert result["id"] is not None
        assert result["citation"].startswith("[TICKET: ")
        assert result["idempotency_hash"] is not None

        # 3. Attempt to reuse the SAME approval token -> MUST BE REJECTED (single-use guarantee)
        reuse_result = service.create_ticket(
            equipment_id=equipment_id,
            title="Titre différent avec même token",
            description="Tentative de rejeu",
            approval_token=token,
            approval_id=str(appr_id),
            user_id=str(user_id),
        )

        assert reuse_result["status_code"] == "rejected"
        assert "Invalid, expired, or already-consumed" in reuse_result["error"]

    def test_create_ticket_database_idempotency(self, settings, pg_engine):
        """Submitting duplicate ticket content returns existing record via idempotency hash."""
        approval_mgr = ApprovalManager(settings=settings, engine=pg_engine)
        service = MaintenanceMCPService(
            settings=settings, engine=pg_engine, approval_manager=approval_mgr
        )

        user_id = SEEDED_TECH_ID
        equipment_id = "PV-SITE-01"
        title = f"Incident disque B03 secteur défectueux {uuid4().hex[:8]}"
        description = "Présence de pré-alerte SMART sur le slot B03."

        # First submission
        appr1, tok1 = approval_mgr.create_approval_request(
            user_id=user_id,
            equipment_id=equipment_id,
            action="create_ticket",
            title=title,
            description=description,
        )
        res1 = service.create_ticket(
            equipment_id=equipment_id,
            title=title,
            description=description,
            approval_token=tok1,
            approval_id=str(appr1),
            user_id=str(user_id),
        )
        assert res1["status_code"] == "created"
        ticket_id = res1["id"]

        # Second submission with fresh approval but identical content
        appr2, tok2 = approval_mgr.create_approval_request(
            user_id=user_id,
            equipment_id=equipment_id,
            action="create_ticket",
            title=title,
            description=description,
        )
        res2 = service.create_ticket(
            equipment_id=equipment_id,
            title=title,
            description=description,
            approval_token=tok2,
            approval_id=str(appr2),
            user_id=str(user_id),
        )

        # Idempotency: returns existing ticket
        assert res2["status_code"] == "already_exists"
        assert res2["id"] == ticket_id
        assert res2["idempotency_hash"] == res1["idempotency_hash"]
