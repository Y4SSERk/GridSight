"""Streamlit UI flows against a mocked API client: login, ask, refusal, tickets, history, logout."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import ANY, MagicMock, patch
from uuid import uuid4

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from gridsight.security.auth import Principal
from gridsight.ui.api_client import ApiError
from gridsight.ui.common import SAMPLE_QUERIES

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.unit

APP_PATH = Path(__file__).resolve().parents[2] / "src" / "gridsight" / "ui" / "app.py"

REPORT_OK = {
    "is_valid": True,
    "total_citations": 1,
    "valid_count": 1,
    "invalid_count": 0,
    "invalid_citations": [],
    "unsupported_claims": [],
}
EVIDENCE = {
    "element_id": "P05-TAB01-R01",
    "document_id": "PV-DOC-001",
    "page_number": 5,
    "element_type": "table_row",
    "content_text": "AL-01: insulation fault on the DC side of inverter INV-01.",
    "score": 0.9,
    "has_asset": False,
    "match_type": "exact_code",
}


def _final(**overrides: Any) -> dict[str, Any]:
    final: dict[str, Any] = {
        "type": "final",
        "intent": "document_retrieval",
        "blocked": False,
        "answer": "Verified answer [DOC: PV-DOC-001 REV: 1.1 PAGE: 5 ELEM: P05-TAB01-R01].",
        "evidence": [EVIDENCE],
        "pending_approval": None,
        "model_calls": 1,
        "refusal_reason": "",
        "citation_report": REPORT_OK,
    }
    final.update(overrides)
    return final


def _principal(perms: list[str]) -> Principal:
    return Principal(
        user_id=uuid4(),
        username="tech-01",
        role="technician",
        access_groups=["default", "technicians"],
        equipment_permissions={"PV-SITE-01": perms},
    )


@contextmanager
def _app(perms: list[str] | None = None) -> Iterator[tuple[AppTest, MagicMock]]:
    """The UI with its API client mocked: no API, store or model is touched."""
    st.cache_data.clear()
    api = MagicMock()
    api.health.return_value = {"checks": {"postgres": True, "qdrant": True, "minio": True}}
    api.platform_status.return_value = {
        "documents": [
            {
                "document_id": "PV-DOC-001",
                "title": "Manuel <PV>",
                "active_revision": "1.1",
                "revision_id": str(uuid4()),
                "text_vectors": 10,
                "visual_vectors": 2,
            }
        ],
        "bucket": "b",
        "bucket_exists": True,
        "answer_providers": ["groq", "ollama"],
    }
    # The entry script re-imports names on every run; helpers look them up at their origin.
    with (
        patch("gridsight.ui.api_client.ApiClient", return_value=api),
        patch("gridsight.experiment.tracking.mlflow_is_running", return_value=False),
    ):
        at = AppTest.from_file(str(APP_PATH), default_timeout=30)
        if perms is not None:
            at.session_state["principal"] = _principal(perms)
            at.session_state["session_token"] = "tok"
        yield at, api


def _texts(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def _on_login_page(at: AppTest) -> bool:
    return any(t.label == "Username" for t in at.text_input)


def test_login_success_failure_and_lockout() -> None:
    with _app() as (at, api):
        api.login.side_effect = [
            ApiError(401, "Invalid credentials"),
            ApiError(429, "Too many failed attempts; locked for 15 minutes"),
            "tok",
        ]
        api.me.return_value = _principal(["read"])
        at.run()
        assert _on_login_page(at)
        at.text_input[0].set_value("tech-01")
        at.text_input[1].set_value("wrong-password")
        at.button[0].click().run()
        assert "Invalid username or password" in _texts(at)

        at.button[0].click().run()
        assert "Too many failed attempts" in _texts(at)

        at.text_input[1].set_value("right-password")
        at.button[0].click().run()
        assert at.session_state["principal"].username == "tech-01"
        assert at.session_state["session_token"] == "tok"
        assert not at.exception


@pytest.mark.parametrize(
    ("behind_proxy", "forwarded", "expected"),
    [
        (True, "203.0.113.9", "203.0.113.9"),
        (True, "2001:db8::7", "2001:db8::7"),
        (True, "198.51.100.1, 203.0.113.9", "203.0.113.9"),  # only the proxy's own entry counts
        (True, "not-an-address", None),
        (True, None, None),
        (False, "203.0.113.9", None),  # no proxy in front: the visitor wrote the header
    ],
)
def test_visitor_address_is_taken_from_the_proxy_only(
    behind_proxy: bool, forwarded: str | None, expected: str | None
) -> None:
    from gridsight.ui import common

    headers = {} if forwarded is None else {"X-Forwarded-For": forwarded}
    with (
        patch.object(
            common,
            "get_ui_settings",
            return_value=MagicMock(gridsight_ui_behind_proxy=behind_proxy),
        ),
        patch.object(common.st, "context", MagicMock(headers=headers)),
    ):
        assert common.visitor_ip() == expected


def test_login_passes_the_visitor_address_to_the_api() -> None:
    with _app() as (at, api), patch("gridsight.ui.common.visitor_ip", return_value="203.0.113.9"):
        api.login.side_effect = ApiError(401, "Invalid credentials")
        at.run()
        at.text_input[0].set_value("tech-01")
        at.text_input[1].set_value("wrong-password")
        at.button[0].click().run()
        api.login.assert_called_once_with("tech-01", "wrong-password", "203.0.113.9")


def test_login_explains_an_unreachable_api() -> None:
    with _app() as (at, api):
        api.login.side_effect = ApiError(0, "connection refused")
        at.run()
        at.text_input[0].set_value("tech-01")
        at.text_input[1].set_value("any-password")
        at.button[0].click().run()
        assert "not reachable" in _texts(at)


def test_suggestion_streams_and_keeps_the_verified_answer() -> None:
    with _app(["read"]) as (at, api):
        api.ask_stream.return_value = iter(
            [{"type": "draft"}, {"type": "token", "text": "Provisional wording"}, _final()]
        )
        at.run()
        assert not at.exception
        _icon, title, prompt = SAMPLE_QUERIES[0]
        at.button(key=f"sample_query_{title}").click().run()
        assert not at.exception
        api.ask_stream.assert_called_once_with(prompt, "PV-SITE-01", [], query_id=ANY)
        text = _texts(at)
        assert "Verified answer" in text
        assert "Provisional wording" not in text  # the draft is replaced by the verified answer
        assert ":green-badge[1 · p.5]" in text  # the citation became a pill
        assert "1 citation verified" in text
        assert "md-src" in text  # one source card (native <details>)
        # The stored result survives a rerun.
        at.run()
        assert "Verified answer" in _texts(at)


def test_answer_runs_in_the_background_and_can_be_stopped() -> None:
    import threading

    with _app(["read"]) as (at, api):
        released = threading.Event()

        def stream(*_: object, **__: object) -> Iterator[dict[str, Any]]:
            yield {"type": "stage", "text": "Searching 1 manual"}
            released.wait(10)  # the API runs until the user stops it
            yield {"type": "cancelled"}

        api.ask_stream.side_effect = stream
        api.cancel_query.side_effect = lambda _id: released.set()
        at.session_state["pending_prompt"] = "AL-01 ?"
        at.run()
        assert not at.exception
        # Still running after the page rendered: live progress, composer disabled, stop shown.
        assert at.chat_input[0].disabled
        conv_id = at.session_state["conversation_id"]
        job = at.session_state["query_jobs"][conv_id]
        assert [b for b in at.button if b.key == f"convstop_{conv_id}"]  # sidebar spinner

        at.button(key="stop_query").click().run()
        query_id = api.ask_stream.call_args.kwargs["query_id"]
        api.cancel_query.assert_called_once_with(query_id)
        assert job.done.wait(5)  # the job thread ends right after the stream does
        at.run()
        assert "You stopped this answer" in _texts(at)
        assert not at.chat_input[0].disabled
        assert not [b for b in at.button if b.key == f"convstop_{conv_id}"]
        assert not at.exception


def test_safety_refusal_is_an_amber_card() -> None:
    with _app(["read"]) as (at, api):
        api.ask_stream.return_value = iter(
            [
                _final(
                    blocked=True,
                    intent=None,
                    answer="Destructive operation refused.",
                    evidence=[],
                    citation_report=None,
                    refusal_reason="destructive_command_block",
                )
            ]
        )
        at.session_state["pending_prompt"] = "Delete the configuration of INV-42"
        at.run()
        text = _texts(at)
        assert "request blocked before any search" in text
        assert "destructive_command_block" in text
        assert not at.exception


def test_ticket_from_workflow_needs_explicit_approval() -> None:
    """The workflow's proposal is step 1; nothing is created until Approve is clicked."""
    approval_id = str(uuid4())
    with _app(["read", "ticket_create"]) as (at, api):
        api.ask_stream.return_value = iter(
            [
                _final(
                    intent="ticket_draft",
                    answer="PROPOSAL...\n\nNo ticket has been created.",
                    evidence=[],
                    citation_report=None,
                    pending_approval={
                        "approval_id": approval_id,
                        "token": "tok-123",
                        "title": "Intervention required on PV-SITE-01",
                        "description": "Ticket opened",
                        "equipment_id": "PV-SITE-01",
                    },
                )
            ]
        )
        api.create_ticket.return_value = {"status_code": "created", "id": "T-1"}
        at.session_state["pending_prompt"] = "Create a ticket"
        at.run()
        assert "needs your approval" in _texts(at)
        api.create_ticket.assert_not_called()

        at.button(key="approve_1").click().run()
        args = api.create_ticket.call_args.args
        assert args[0] == "PV-SITE-01"
        assert args[3:] == (approval_id, "tok-123")
        assert "Ticket T-1 created" in _texts(at)
        assert not at.exception


def test_draft_ticket_from_answer_and_duplicate_message() -> None:
    with _app(["read", "ticket_create"]) as (at, api):
        api.ask_stream.return_value = iter([_final()])
        api.propose_ticket.return_value = {
            "approval_id": str(uuid4()),
            "approval_token": "tok-456",
            "expires_in_seconds": 300,
        }
        api.create_ticket.return_value = {"status_code": "already_exists", "id": "T-9"}
        at.session_state["pending_prompt"] = "AL-01 ?"
        at.run()
        at.button(key="mkticket_1").click().run()
        api.propose_ticket.assert_called_once()
        api.create_ticket.assert_not_called()
        at.button(key="approve_1").click().run()
        assert "identical open ticket already exists" in _texts(at)


def test_ticket_button_hidden_without_permission() -> None:
    with _app(["read"]) as (at, api):
        api.ask_stream.return_value = iter([_final()])
        at.session_state["pending_prompt"] = "AL-01 ?"
        at.run()
        assert not [b for b in at.button if b.key == "mkticket_1"]


def test_history_and_open_tickets_views() -> None:
    with _app(["read"]) as (at, api):
        api.history.return_value = [
            {"ticket_id": "INC-104", "event_date": "2026-09-18", "citation": "[HIST: INC-104]"}
        ]
        api.open_tickets.return_value = []
        at.run()
        at.switch_page("views/history.py").run()
        api.history.assert_called_with("PV-SITE-01")
        assert at.session_state["mcp_history_data"][0]["ticket_id"] == "INC-104"

        at.session_state["_history_view"] = "Open tickets"
        at.run()
        api.open_tickets.assert_called_with("PV-SITE-01")
        assert "No open tickets" in _texts(at)
        assert not at.exception


def test_platform_page_escapes_document_titles() -> None:
    with _app(["read"]) as (at, _):
        at.run()
        at.switch_page("views/platform.py").run()
        assert not at.exception
        assert [m.label for m in at.metric][:2] == ["active revisions", "text vectors"]
        assert "<PV>" not in _texts(at)


def test_expired_session_returns_to_login() -> None:
    with _app(["read"]) as (at, api):
        api.history.side_effect = ApiError(401, "Invalid or expired session")
        at.run()
        at.switch_page("views/history.py").run()
        assert "principal" not in at.session_state
        assert _on_login_page(at)


def test_logout_returns_to_login() -> None:
    with _app(["read"]) as (at, api):
        at.run()
        at.button(key="btn_logout").click().run()
        api.logout.assert_called_once_with()
        assert _on_login_page(at)


@pytest.mark.parametrize("failure", [False, True])
def test_recording_is_transcribed_into_the_composer_for_checking(failure: bool) -> None:
    """A recording is never sent as is: its transcript waits in the composer, photos too."""
    from gridsight.ui import chat

    recording = MagicMock(type="audio/wav")
    recording.getvalue.return_value = b"RIFF..."
    api = MagicMock()
    if failure:
        api.transcribe.side_effect = ApiError(422, "No speech was recognised")
    else:
        api.transcribe.return_value = "string 3 trips at noon"
    state: dict[str, Any] = {}
    photo = [("el.png", b"\x89PNG")]
    with (
        patch.object(chat.st, "session_state", state),
        patch.object(chat.st, "rerun") as rerun,
        patch.object(chat.c, "api", return_value=api),
    ):
        chat._transcribe_into_composer("Why does", photo, recording)
    api.transcribe.assert_called_once_with(b"RIFF...", "audio/wav")
    rerun.assert_called_once()
    assert state["voice_images"] == photo
    if failure:
        assert state["composer_transcript"] == "Why does"  # the typed words are kept
        assert "No speech" in state["composer_error"]
    else:
        assert state["composer_transcript"] == "Why does string 3 trips at noon"
        assert "1 photo(s) will go with it" in state["composer_hint"]


@pytest.mark.parametrize(
    ("providers", "shown"),
    [(["groq", "ollama"], "cloud model · Groq"), (["ollama"], "local model · Ollama"), (None, "")],
)
def test_composer_names_where_questions_go(providers: list[str] | None, shown: str) -> None:
    """The label used to say "local model" while questions went to a cloud provider."""
    from gridsight.ui import chat

    label = chat._model_label(providers)
    assert shown in label
    assert bool(label) == bool(shown)
