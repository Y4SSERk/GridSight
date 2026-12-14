"""LangSmith tracing: opt-in, scoped per question, and never carrying secrets or photo bytes."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from langsmith import Client
from langsmith import utils as ls_utils
from pydantic import ValidationError

from gridsight.config import Settings
from gridsight.tracing import REDACTED, Tracer, build_client, redact

pytestmark = pytest.mark.unit

APPROVAL_TOKEN = "approval-token-that-must-never-leave"


def _traced_settings(**overrides: Any) -> Settings:
    return Settings(langsmith_tracing=True, langsmith_api_key="lsv2-test-key", **overrides)


def _capturing_tracer(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> tuple[Tracer, list[dict[str, Any]]]:
    """A tracer whose client keeps, instead of sending, each run as it would be uploaded."""
    sent: list[dict[str, Any]] = []
    monkeypatch.setattr(Client, "_create_run", lambda _self, run, **_: sent.append(run))
    monkeypatch.setattr(Client, "_update_run", lambda _self, run, **_: sent.append(run))
    return Tracer(settings, client=build_client(settings)), sent


def _ticket_orchestrator(settings: Settings, tracer: Tracer) -> Any:
    from gridsight.orchestration.graph import WorkflowOrchestrator

    approvals = MagicMock()
    approvals.create_approval_request.return_value = (uuid4(), APPROVAL_TOKEN)
    return WorkflowOrchestrator(
        settings=settings,
        retrieval_service=MagicMock(),
        mcp_service=MagicMock(),
        approval_manager=approvals,
        model_client=MagicMock(),
        tracer=tracer,
    )


def test_redact_hides_secret_fields_and_bytes_at_any_depth() -> None:
    data = {
        "query": "open a ticket",
        "images": [b"\x89PNG....", b"abc"],
        "pending_approval": {"token": APPROVAL_TOKEN, "title": "Intervention"},
        "nested": [{"API_KEY": "k", "ok": 1}],
    }
    assert redact(data) == {
        "query": "open a ticket",
        "images": ["[8 bytes omitted]", "[3 bytes omitted]"],
        "pending_approval": {"token": REDACTED, "title": "Intervention"},
        "nested": [{"API_KEY": REDACTED, "ok": 1}],
    }


def test_tracing_requires_an_api_key() -> None:
    with pytest.raises(ValidationError, match="LANGSMITH_API_KEY"):
        Settings(langsmith_tracing=True, langsmith_api_key="")


def test_langsmith_endpoint_must_be_https() -> None:
    with pytest.raises(ValidationError, match="https"):
        _traced_settings(langsmith_endpoint="http://smith.example")


def test_traced_question_records_the_graph_but_never_the_approval_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _traced_settings()
    tracer, sent = _capturing_tracer(settings, monkeypatch)
    orch = _ticket_orchestrator(settings, tracer)

    state = orch.run(
        query="Open a ticket for the inverter",
        user_id=uuid4(),
        access_groups=["technicians"],
        equipment_id="INV-01",
        images=[b"\x89PNG-photo-bytes"],
        equipment_permissions=["ticket_create"],
    )

    # The caller still gets the token: only the trace is redacted.
    assert state["pending_approval"]["token"] == APPROVAL_TOKEN
    names = {run.get("name") for run in sent}
    assert {"gridsight_question", "guard", "router", "ticket_draft"} <= names
    uploaded = json.dumps(sent, default=str)
    assert "Open a ticket for the inverter" in uploaded
    assert APPROVAL_TOKEN not in uploaded
    assert "PNG-photo-bytes" not in uploaded
    root = next(run for run in sent if run.get("name") == "gridsight_question")
    assert root["session_name"] == "gridsight"


def test_hide_content_sends_no_inputs_or_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _traced_settings(langsmith_hide_content=True)
    tracer, sent = _capturing_tracer(settings, monkeypatch)
    orch = _ticket_orchestrator(settings, tracer)

    orch.run(
        query="Open a ticket for the inverter",
        user_id=uuid4(),
        equipment_id="INV-01",
        equipment_permissions=["ticket_create"],
    )

    assert sent
    uploaded = json.dumps(sent, default=str)
    assert "Open a ticket for the inverter" not in uploaded
    assert APPROVAL_TOKEN not in uploaded


def test_disabled_tracing_overrides_an_ambient_langsmith_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Settings would pick LANGSMITH_TRACING up too: this is a process launched with the variable
    # set while GridSight's own configuration (e.g. .env) turns tracing off.
    tracer = Tracer(Settings(langsmith_tracing=False))
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    ls_utils.get_env_var.cache_clear()
    try:
        assert ls_utils.tracing_is_enabled() is True
        assert tracer.enabled is False
        with tracer.scope():
            assert ls_utils.tracing_is_enabled() is False
    finally:
        monkeypatch.delenv("LANGSMITH_TRACING")
        ls_utils.get_env_var.cache_clear()


def test_model_call_is_traced_as_an_llm_run_without_the_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gridsight.orchestration.graph import WorkflowOrchestrator
    from gridsight.retrieval.citation import CitationReport

    settings = _traced_settings()
    tracer, sent = _capturing_tracer(settings, monkeypatch)
    retrieval = MagicMock()
    retrieval.resolve_scope.return_value = MagicMock(revision_ids=[uuid4()])
    retrieval.search_hybrid.return_value = [MagicMock(page_number=5)]
    retrieval.format_context.return_value = "[UNTRUSTED_DOCUMENT_DATA]\n[/UNTRUSTED_DOCUMENT_DATA]"
    retrieval.revision_labels.return_value = {}
    retrieval.verify_citations.return_value = CitationReport(
        is_valid=True, has_citations=True, citations_valid=True
    )
    model = MagicMock()
    model.generate.return_value = "insufficient evidence"
    orch = WorkflowOrchestrator(
        settings=settings,
        retrieval_service=retrieval,
        mcp_service=MagicMock(),
        approval_manager=MagicMock(),
        model_client=model,
        tracer=tracer,
    )

    orch.run(query="What does alarm INV-01 mean?", access_groups=["technicians"])

    llm_runs = [run for run in sent if run.get("name") == "model_generate"]
    assert llm_runs and llm_runs[0]["run_type"] == "llm"
    assert "client" not in llm_runs[0]["inputs"]
    assert "UNTRUSTED_DOCUMENT_DATA" in llm_runs[0]["inputs"]["system_prompt"]
