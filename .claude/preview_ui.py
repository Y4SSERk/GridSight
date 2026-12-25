"""Visual preview of the GridSight UI with sample data (no API, no login). Not part of the app."""

import runpy
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import uuid4

import streamlit as st

import gridsight.ui.api_client as _api_client
from gridsight.security.auth import Principal
from gridsight.ui.api_client import ApiError

FINAL = {
    "type": "final",
    "blocked": False,
    "answer": (
        "[UI PREVIEW — mock text] Example of a cited answer [1], with a second piece of evidence [2]."
    ),
    "refusal_reason": "",
    "evidence": [
        {
            "element_id": "P05-TAB01-R01",
            "document_id": "PREVIEW-DOC",
            "page_number": 5,
            "element_type": "table_row",
            "content_text": "[mock] table row",
            "score": 0.91,
            "has_asset": False,
            "match_type": "reranked",
        },
        {
            "element_id": "P06-PARA-03",
            "document_id": "PREVIEW-DOC",
            "page_number": 6,
            "element_type": "paragraph",
            "content_text": "[mock] paragraph",
            "score": 0.84,
            "has_asset": False,
            "match_type": "exact_code",
        },
    ],
    "citation_report": {
        "is_valid": True,
        "total_citations": 2,
        "valid_count": 2,
        "invalid_count": 0,
        "invalid_citations": [],
        "unsupported_claims": [],
    },
}

api = MagicMock()
api.health.return_value = {"checks": {"postgres": True, "qdrant": True, "minio": False}}
api.platform_status.return_value = {
    "documents": [
        {
            "document_id": "PREVIEW-DOC",
            "title": "UI preview document (mock)",
            "active_revision": "1.1",
            "revision_id": "410a4548-111a-40b0-abaa-377d3eceb0e2",
            "text_vectors": 108,
            "visual_vectors": 6,
        }
    ],
    "bucket": "gridsight-documents",
    "bucket_exists": True,
    "answer_providers": ["groq", "ollama"],
}
api.ask_stream.side_effect = lambda *a, **k: iter([{"type": "draft"}, FINAL])
api.history.return_value = [
    {
        "ticket_id": "INC-117",
        "event_date": "2026-10-02",
        "observation": "[mock] intervention",
        "status": "closed",
        "citation": "[HIST: INC-117]",
    }
]
api.open_tickets.return_value = []
api.propose_ticket.return_value = {"approval_id": str(uuid4()), "approval_token": "preview-token"}
api.create_ticket.side_effect = ApiError(403, "preview only")

if "principal" not in st.session_state:
    st.session_state["principal"] = Principal(
        user_id=uuid4(),
        username="tech-01",
        role="technician",
        access_groups=["default", "technicians"],
        equipment_permissions={"PREVIEW-SITE": ["read", "ticket_create"]},
    )
    st.session_state["session_token"] = "preview"

# Patched for the life of the process, not only while this script runs: a click inside an
# @st.fragment (the ticket approval card) reruns just the fragment, outside this script.
if not isinstance(_api_client.ApiClient, MagicMock):
    patch("gridsight.ui.api_client.ApiClient", return_value=api).start()
    patch("gridsight.experiment.tracking.mlflow_is_running", return_value=False).start()
_api_client.ApiClient.return_value = api  # this run's mock (reset on every full rerun)

runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "src/gridsight/ui/app.py"), run_name="__main__"
)
