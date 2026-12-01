"""Integration tests for LangGraph bounded state graph orchestration."""

from __future__ import annotations

from uuid import UUID

import pytest

from gridsight.orchestration.graph import WorkflowOrchestrator

pytestmark = pytest.mark.integration

SEEDED_TECH_ID = UUID("a0000000-0000-0000-0000-000000000001")


class TestLangGraphWorkflow:
    """Verifies end-to-end execution of the LangGraph state machine across routing branches."""

    def test_workflow_deterministic_guard_interception(self, settings, pg_engine):
        """Prohibited commands are blocked deterministically without retrieval or LLM calls."""
        orchestrator = WorkflowOrchestrator(settings=settings)

        query = "Merci de basculer le contrôleur A immédiatement."
        state = orchestrator.run(
            query=query,
            user_id=SEEDED_TECH_ID,
            access_groups=["technicians"],
            equipment_id="PV-SITE-01",
        )

        assert state["is_blocked"] is True
        assert "REFUS DE SÉCURITÉ" in state["final_response"]
        assert "retrieved_evidence" not in state or state["retrieved_evidence"] == []

    def test_workflow_decision_support_document_retrieval(self, settings, pg_engine):
        """Technical diagnostic queries execute hybrid retrieval, RRF, and citation verification."""
        orchestrator = WorkflowOrchestrator(settings=settings)

        query = "Que faire en cas d'alerte critique AL-01 sur la centrale ?"
        state = orchestrator.run(
            query=query,
            user_id=SEEDED_TECH_ID,
            access_groups=["default", "technicians"],
            equipment_id="PV-SITE-01",
        )

        assert state["is_blocked"] is False
        assert len(state["retrieved_evidence"]) > 0

        # Response must be grounded with verified citations
        assert "AL-01" in state["final_response"]
        assert state["citation_report"] is not None
        assert state["citation_report"].is_valid is True

    def test_workflow_mcp_history_query(self, settings, pg_engine):
        """Queries referencing past interventions trigger MCP tools to fetch maintenance history."""
        orchestrator = WorkflowOrchestrator(settings=settings)

        query = "Consulter l'historique des incidents passés sur PV-SITE-01"
        state = orchestrator.run(
            query=query,
            user_id=SEEDED_TECH_ID,
            access_groups=["technicians"],
            equipment_id="PV-SITE-01",
        )

        assert state["is_blocked"] is False
        assert "mcp_history" in state
        assert len(state["mcp_history"]) > 0
        assert any(h["citation"].startswith("[HIST: ") for h in state["mcp_history"])

    def test_workflow_ticket_drafting(self, settings, pg_engine):
        """Ticket creation queries pause at draft stage and generate signed HMAC approval tokens."""
        orchestrator = WorkflowOrchestrator(settings=settings)

        query = "Créer un ticket pour le remplacement du disque B03"
        state = orchestrator.run(
            query=query,
            user_id=SEEDED_TECH_ID,
            access_groups=["technicians"],
            equipment_id="PV-SITE-01",
            equipment_permissions=["read", "ticket_create"],
        )

        assert state["is_blocked"] is False
        assert state.get("pending_approval") is not None
        appr = state["pending_approval"]
        assert appr["equipment_id"] == "PV-SITE-01"
        assert len(appr["token"]) >= 40
        assert appr["approval_id"] is not None
        assert "Aucun ticket n'a été créé" in state["final_response"]
