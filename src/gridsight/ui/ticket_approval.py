"""The two-step ticket approval in the conversation: draft (proposal), then explicit approval.

Step 1 asks the API for a single-use approval bound to the exact ticket content; step 2 sends
it back with the user's explicit confirmation. Nothing is written before step 2.
"""

from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING, Any

import streamlit as st

from gridsight.ui import common as c
from gridsight.ui.api_client import ApiError
from gridsight.ui.evidence import citations_in
from gridsight.ui.registry import split_description

if TYPE_CHECKING:
    from gridsight.security.auth import Principal


def _propose(msg: dict[str, Any], equipment_id: str, title: str, description: str) -> None:
    try:
        proposal = c.api().propose_ticket(equipment_id, title, description)
    except ApiError as exc:
        if exc.status == 401:
            c.show_api_error(exc, "Ticket not drafted")
        msg["ticket"] = {"state": "error", "error": c.describe_api_error(exc, "Ticket not drafted")}
        return
    msg["ticket"] = {
        "approval_id": proposal["approval_id"],
        "token": proposal["approval_token"],
        "title": title,
        "description": description,
        "equipment_id": equipment_id,
        "expires_at": time.time()
        + float(proposal.get("expires_in_seconds", c.APPROVAL_TTL_SECONDS)),
        "state": "pending",
    }


def draft_from_answer(msg: dict[str, Any]) -> None:
    """Step 1 of the two-step approval, from an answer: a proposal bound to this content."""
    equipment_id = msg["equipment_id"]
    question = msg.get("question", "").strip() or "Inspection photo"
    refs = citations_in((msg.get("result") or {}).get("answer", ""))
    title = f"{equipment_id} : {question}"[:200]
    description = f"Technician request: {question}"
    if refs:
        description += "\n\nReferences: " + " ".join(refs)
    _propose(msg, equipment_id, title, description[:5000])


def _approve(ticket: dict[str, Any]) -> None:
    """Step 2: the explicit confirmation, consuming the single-use approval."""
    try:
        res = c.api().create_ticket(
            ticket["equipment_id"],
            ticket["title"],
            ticket["description"],
            ticket["approval_id"],
            ticket["token"],
        )
    except ApiError as exc:
        if exc.status == 401:
            c.show_api_error(exc, "Ticket not created")
        ticket.update(state="error", error=c.describe_api_error(exc, "Ticket not created"))
        return
    if res.get("status_code") == "created":
        ticket.update(state="created", id=res.get("id"))
    elif res.get("status_code") == "already_exists":
        ticket.update(state="dupe", id=res.get("id"))
    else:
        ticket.update(state="error", error=f"Ticket not created: {res.get('error')}")


def _approval_body(ticket: dict[str, Any], left: int) -> str:
    """The draft, laid out to read at a glance: status and countdown, the title, a quiet meta
    line, the request, then the manual references as chips. Every value is escaped."""
    equipment = str(ticket["equipment_id"])
    title = str(ticket["title"])
    shown_title = re.sub(rf"^{re.escape(equipment)}\s*:\s*", "", title) or title
    body_text, refs = split_description(str(ticket["description"]))
    request = body_text.split(":", 1)[-1].strip() if ":" in body_text else body_text
    body = (
        f'<p class="md-ap-desc">{c.esc(body_text)}</p>'
        if body_text and request not in shown_title
        else ""
    )
    chips = "".join(
        f'<span class="md-tk-ref" title="{c.esc(m.group(0))}">'
        f"p.{c.esc(m['page'])} · {c.esc(m['elem'])}</span>"
        for m in refs
    )
    return (
        '<div class="md-ap-head">'
        f'<span class="md-ap-st">{c.dot("w")}Ticket draft · needs your approval</span>'
        f'<span class="md-ap-time">{left // 60}:{left % 60:02d} left</span></div>'
        f'<div class="md-ap-title">{c.esc(shown_title)}</div>'
        f'<div class="md-ap-meta">{c.esc(equipment)} · single use · bound to you and this text</div>'
        + body
        + (f'<div class="md-tk-refs"><span>sources</span>{chips}</div>' if chips else "")
    )


@st.fragment(run_every=1)
def _approval_card(i: int, conv_id: str) -> None:
    """Amber approval card with a live 5-minute countdown (only this fragment reruns)."""
    if st.session_state.get("conversation_id") != conv_id or i >= len(c.messages()):
        return
    ticket = c.messages()[i].get("ticket") or {}
    if ticket.get("state") != "pending":
        return
    left = c.seconds_left(ticket)
    if left == 0:
        ticket["state"] = "expired"
        st.rerun()
    with st.container(border=True, key=f"approval_{i}"):
        st.markdown(_approval_body(ticket, left), unsafe_allow_html=True)
        with st.container(
            key=f"apacts_{i}", horizontal=True, vertical_alignment="center", gap="small"
        ):
            approve = st.button(
                "Approve and create", type="primary", key=f"approve_{i}", icon=":material/check:"
            )
            discard = st.button("Discard", type="tertiary", key=f"discard_{i}")
            approval_id = str(ticket["approval_id"])
            st.markdown(
                f'<div class="md-ap-id" title="approval {c.esc(approval_id)}">'
                f"approval {c.esc(approval_id[:8])}</div>",
                unsafe_allow_html=True,
            )
    if approve:
        _approve(ticket)
        st.rerun()
    if discard:
        ticket["state"] = "discarded"
        st.rerun()


def render_ticket(i: int, msg: dict[str, Any], user: Principal) -> None:
    ticket = msg.get("ticket")
    if not ticket:
        return
    state = ticket["state"]
    if state == "pending":
        _approval_card(i, st.session_state.get("conversation_id", ""))
    elif state == "created":
        c.card(
            "ok",
            f"{c.dot('g')}<b>Ticket {c.esc(str(ticket.get('id', '')))} created</b>"
            '<span class="md-t md-tg">approval consumed</span>',
            '<div class="md-kv">'
            f"<span>equipment</span><b>{c.esc(ticket['equipment_id'])}</b>"
            f"<span>title</span><p>{c.esc(ticket['title'])}</p></div>",
        )
    elif state == "dupe":
        ticket_id = str(ticket.get("id", ""))
        with st.container(key=f"dupe_{i}", horizontal=True, vertical_alignment="center"):
            st.markdown(
                f'<div class="md-ap-st">{c.dot("w")}Already open</div>'
                '<div class="md-dupe-title">An identical open ticket already exists</div>'
                f'<div class="md-ap-meta" title="ticket {c.esc(ticket_id)}">'
                f"Nothing new was created · ticket {c.esc(ticket_id[:8])}</div>",
                unsafe_allow_html=True,
            )
            st.page_link("views/tickets.py", label="Open tickets", icon=":material/arrow_forward:")
    elif state == "discarded":
        c.card("neutral", "Draft discarded. Nothing was written.")
    else:  # expired or error
        text = (
            "This approval expired. Nothing was written."
            if state == "expired"
            else str(ticket.get("error", "Ticket not created."))
        )
        c.card("neutral", c.esc(text))
        if (
            "title" in ticket
            and user.can(ticket["equipment_id"], "ticket_create")
            and st.button("Draft again", key=f"redraft_{i}", icon=":material/refresh:")
        ):
            _propose(msg, ticket["equipment_id"], ticket["title"], ticket["description"])
            st.rerun()
