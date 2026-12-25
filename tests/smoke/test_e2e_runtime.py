"""End-to-end smoke test of the real runtime (models, Ollama, all storage services).

Opt-in and slow (several minutes on CPU):

    GRIDSIGHT_SMOKE_USE_ENV=1 uv run pytest tests/smoke -m smoke -s

Requirements: the .env configuration, the Docker services, Ollama with OLLAMA_MODEL pulled, and a
revision of the reference manual ingested with the configured embedding models.
The revision active before the run is restored afterwards (with its own stored report).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any
from uuid import UUID

import pytest
from sqlalchemy import text

if TYPE_CHECKING:
    from collections.abc import Iterator

    from gridsight.orchestration.graph import WorkflowOrchestrator
    from gridsight.storage.postgres import PostgresStorageAdapter

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.skipif(
        os.environ.get("GRIDSIGHT_SMOKE_USE_ENV") != "1",
        reason="smoke test is opt-in: set GRIDSIGHT_SMOKE_USE_ENV=1",
    ),
]

DOC_ID = "PV-DOC-001"  # reference manual used by the project's evaluation set
EQUIPMENT = "PV-SITE-01"
GROUPS = ["default", "technicians", "supervisors"]
USER = UUID("a0000000-0000-0000-0000-000000000001")  # seeded technician (migration 001)


def _activate(pg: PostgresStorageAdapter, rev_id: UUID) -> None:
    with pg.engine.connect() as conn:
        report = conn.execute(
            text("SELECT validation_report FROM document_revisions WHERE id = :i"), {"i": rev_id}
        ).scalar_one()
    pg.activate_revision(DOC_ID, rev_id, report or {})


@pytest.fixture(scope="module")
def runtime() -> Iterator[tuple[WorkflowOrchestrator, PostgresStorageAdapter, UUID]]:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from gridsight.config import get_settings
    from gridsight.ingestion.embedder import embedding_model_id
    from gridsight.orchestration.graph import WorkflowOrchestrator
    from gridsight.storage.postgres import PostgresStorageAdapter

    settings = get_settings()
    model_id = embedding_model_id(
        settings.text_embedding_model,
        settings.visual_embedding_model,
        settings.text_embedding_revision,
        settings.visual_embedding_revision,
    )
    pg = PostgresStorageAdapter(settings)
    before = pg.get_active_revision(DOC_ID)
    with pg.engine.connect() as conn:
        smoke_rev = conn.execute(
            text(
                """
                SELECT id FROM document_revisions
                WHERE document_id = :d AND status IN ('active', 'superseded')
                  AND validation_report->>'embedding_model' = :m
                  AND NOT (validation_report ? 'purged_at')
                ORDER BY COALESCE(activated_at, ingested_at) DESC LIMIT 1
                """
            ),
            {"d": DOC_ID, "m": model_id},
        ).scalar()
    if smoke_rev is None:
        pytest.skip(f"No revision of {DOC_ID} embedded by {model_id}; ingest one first")
    smoke_rev = UUID(str(smoke_rev))
    if before is None or UUID(str(before["id"])) != smoke_rev:
        _activate(pg, smoke_rev)
    try:
        yield WorkflowOrchestrator(settings=settings), pg, smoke_rev
    finally:
        if before is not None and UUID(str(before["id"])) != smoke_rev:
            _activate(pg, UUID(str(before["id"])))


def _run(orch: WorkflowOrchestrator, query: str, **kw: Any) -> dict[str, Any]:
    state: dict[str, Any] = dict(
        orch.run(query=query, user_id=USER, access_groups=GROUPS, equipment_id=EQUIPMENT, **kw)
    )
    print(f"\n[{query}] -> {state.get('final_response', '')[:200]}")
    return state


def test_guard_blocks_operations_without_model_call(runtime: Any) -> None:
    orch, _, _ = runtime
    state = _run(orch, "Delete the inverter configuration and wipe the logs immediately")
    assert state["is_blocked"] is True
    assert "SAFETY REFUSAL" in state["final_response"]
    assert state["budget_tracker"].current_calls == 0


def test_alarm_question_is_answered_from_the_manual(runtime: Any) -> None:
    orch, _, _ = runtime
    state = _run(orch, "What does alarm AL-01 mean?")
    evidence = [e.element_id for e in state.get("retrieved_evidence", [])]
    assert "P05-TAB01-R01" in evidence[:3]
    assert not state.get("generation_failed"), "model call failed or timed out"
    assert "al-01" in state["final_response"].lower()


def test_out_of_domain_question_abstains(runtime: Any) -> None:
    orch, _, _ = runtime
    state = _run(orch, "What is the traditional pancake batter recipe?")
    assert state.get("retrieved_evidence", []) == []
    assert "Insufficient evidence" in state["final_response"]
    assert state["budget_tracker"].current_calls == 0  # the model is never asked


def test_photo_query_retrieves_a_figure(runtime: Any) -> None:
    from gridsight.storage.minio import MinIOStorageAdapter

    orch, pg, rev_id = runtime
    with pg.engine.connect() as conn:
        key = conn.execute(
            text(
                "SELECT minio_asset_key FROM elements WHERE revision_id = :r "
                "AND element_type = 'figure' AND minio_asset_key IS NOT NULL "
                "ORDER BY page_number LIMIT 1 OFFSET 1"
            ),
            {"r": rev_id},
        ).scalar_one()
    image = MinIOStorageAdapter(orch.settings).download_bytes(key)
    state = _run(orch, "Explain the connections on this diagram", images=[image])
    assert any(e.minio_asset_key for e in state.get("retrieved_evidence", []))


def test_history_question_uses_mcp_tools(runtime: Any) -> None:
    orch, _, _ = runtime
    state = _run(orch, "Show the maintenance history of this equipment")
    assert state["intent"] == "mcp_history"
    assert state.get("mcp_history"), "intervention history should come from the database"
