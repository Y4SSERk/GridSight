"""History, Tickets and Platform pages: read-only views over the API."""

from __future__ import annotations

import re
from datetime import date
from typing import Any

import streamlit as st

from gridsight.ui import common as c
from gridsight.ui.api_client import ApiError


def _rows(loader: str, equipment_id: str) -> list[dict[str, Any]] | None:
    """history / open_tickets for one equipment; None (explained) when the API refuses."""
    try:
        rows: list[dict[str, Any]] = getattr(c.api(), loader)(equipment_id)
    except ApiError as exc:
        c._show_api_error(exc, "Could not load the registry")
        return None
    return rows


def _when(value: Any) -> str:
    """ISO timestamp -> "2026-11-29 22:13" (anything else is shown as given)."""
    text = str(value or "")
    return text[:16].replace("T", " ") if len(text) >= 16 and text[10:11] == "T" else text


_REF = re.compile(
    r"\[DOC:\s*(?P<doc>[^\]\s]+)\s+REV:\s*(?P<rev>[^\]\s]+)\s+PAGE:\s*(?P<page>[^\]\s]+)"
    r"\s+ELEM:\s*(?P<elem>[^\]]+?)\s*\]"
)
_REF_HEAD = re.compile(r"\s*R[ée]f[ée]rences\s*:\s*$", re.IGNORECASE)


def split_description(text: str) -> tuple[str, list[re.Match[str]]]:
    """Free text of a ticket description, and the manual citations it ends with (if any)."""
    refs = list(_REF.finditer(text))
    if not refs:
        return text.strip(), []
    body = _REF_HEAD.sub("", text[: refs[0].start()]).strip()
    return body, refs


def _extras(row: dict[str, Any], shown: set[str]) -> list[tuple[str, str]]:
    """Fields the API returns beyond those a card lays out (e.g. the citation): never dropped."""
    return [
        (k.replace("_", " "), str(v))
        for k, v in row.items()
        if k not in shown and v not in (None, "")
    ]


def _registry_card(
    title: str,
    status: str,
    meta: list[str],
    body: list[str],
    details: list[tuple[str, str]],
) -> None:
    """One registry entry (open ticket or past intervention) as a card.

    Title and status up front, a quiet meta line, the body, and the audit fields folded into
    "Details". The whole card is a native <details>: a click anywhere on it opens/closes them.
    ``title``, ``status``, ``meta`` and ``details`` are raw values (escaped here); ``body`` is
    already-escaped markup.
    """
    head = (
        f'<div class="md-tk-head"><b class="md-tk-title">{c.esc(title)}</b>'
        f'<span class="md-tk-st">{c.dot("g")}{c.esc(status)}</span></div>'
        f'<div class="md-tk-meta">{" · ".join(c.esc(m) for m in meta if m)}</div>'
    )
    grid = "".join(
        f"<span>{c.esc(label)}</span><code>{c.esc(value)}</code>"
        for label, value in details
        if value
    )
    st.markdown(
        f'<details class="md-card md-ok md-tk"><summary>{head}{"".join(body)}'
        f'<div class="md-tk-toggle">Details</div></summary>'
        f'<div class="md-tk-more"><div class="md-kv">{grid}</div></div></details>',
        unsafe_allow_html=True,
    )


def _ticket_cards(rows: list[dict[str, Any]]) -> None:
    """Open tickets: the question as title, cited manual elements as chips, audit fields folded.

    Every field the API returns is shown; every value is escaped.
    """
    shown = {"id", "status", "equipment_id", "title", "description", "created_by", "created_at"}
    for row in rows:
        ticket_id = str(row.get("id", ""))
        title = str(row.get("title", ""))
        equipment = str(row.get("equipment_id", ""))
        shown_title = re.sub(rf"^{re.escape(equipment)}\s*:\s*", "", title) if equipment else title
        body_text, refs = split_description(str(row.get("description", "")))
        request = body_text.split(":", 1)[-1].strip() if ":" in body_text else body_text
        body = []
        if body_text and request not in title:  # skip a description that only restates the title
            body.append(f'<p class="md-tk-desc">{c.esc(body_text)}</p>')
        if refs:
            chips = "".join(
                f'<span class="md-tk-ref" title="{c.esc(m.group(0))}">'
                f"p.{c.esc(m['page'])} · {c.esc(m['elem'])}</span>"
                for m in refs
            )
            body.append(f'<div class="md-tk-refs"><span>sources</span>{chips}</div>')
        _registry_card(
            shown_title or title,
            str(row.get("status", "")),
            [equipment, _when(row.get("created_at")), ticket_id[:8]],
            body,
            [
                ("ticket id", ticket_id),
                ("created by", str(row.get("created_by", ""))),
                *_extras(row, shown),
            ],
        )


def _date_parts(value: Any) -> tuple[str, str]:
    """ISO date -> ("05 Jan", "2026"); anything else is shown as given, with no year line."""
    text = str(value or "")
    try:
        day = date.fromisoformat(text[:10])
    except ValueError:
        return text, ""
    return day.strftime("%d %b"), str(day.year)


def _history_timeline(rows: list[dict[str, Any]]) -> None:
    """Past interventions as a vertical timeline, most recent first: date on the left, a rail
    with one node per intervention, and the report on the right.

    The equipment is the page's own scope (in its header); every other field the API returns is
    shown (the record id as the reference's tooltip, the rest on the entry's foot line); every
    value is escaped.
    """
    shown = {"id", "equipment_id", "ticket_id", "event_date", "observation", "status"}
    ordered = sorted(rows, key=lambda r: str(r.get("event_date") or ""), reverse=True)
    items = []
    for row in ordered:
        day, year = _date_parts(row.get("event_date"))
        ref = str(row.get("ticket_id", "")) or "Intervention"
        status = str(row.get("status", ""))
        foot = " · ".join(c.esc(value) for _, value in _extras(row, shown))
        items.append(
            '<li class="md-tl-item">'
            f'<div class="md-tl-date"><b>{c.esc(day)}</b><span>{c.esc(year)}</span></div>'
            '<div class="md-tl-rail"><i></i></div>'
            '<div class="md-tl-body">'
            f'<div class="md-tl-head"><b title="{c.esc(str(row.get("id", "")))}">{c.esc(ref)}</b>'
            + (f'<span class="md-tl-st">{c.esc(status)}</span>' if status else "")
            + "</div>"
            f'<p class="md-tl-text">{c.esc(str(row.get("observation", "")))}</p>'
            + (f'<div class="md-tl-foot">{foot}</div>' if foot else "")
            + "</div></li>"
        )
    st.markdown(f'<ol class="md-tl">{"".join(items)}</ol>', unsafe_allow_html=True)


def _copy_view() -> None:
    st.session_state["history_view"] = st.session_state["_history_view"] or "Resolved"


def history_page() -> None:
    user = c.principal()
    if user is None:
        return
    c.top_bar("History")
    equipment_id = c.current_equipment(user)
    c.page_header(
        "History",
        "Interventions recorded in the maintenance registry for "
        f"<b>{c.esc(equipment_id or 'no equipment')}</b>.",
    )
    cols = st.columns([2.2, 2.4, 1.4], vertical_alignment="center")
    with cols[0]:
        equipment_id = c.equipment_picker(user, key="history")
    with cols[1]:
        view = st.segmented_control(
            "View",
            ["Resolved", "Open tickets"],
            default=st.session_state.get("history_view", "Resolved"),
            key="_history_view",
            label_visibility="collapsed",
            on_change=_copy_view,
        )
    if not equipment_id:
        c.empty_state("Your account has no equipment permission.")
        return
    if (view or "Resolved") == "Resolved":
        rows = _rows("history", equipment_id)
        st.session_state["mcp_history_data"] = rows
        if rows:
            _history_timeline(rows)
        elif rows is not None:
            c.empty_state("No intervention recorded for this equipment.")
    else:
        rows = _rows("open_tickets", equipment_id)
        st.session_state["mcp_open_tickets_data"] = rows
        if rows:
            _ticket_cards(rows)
        elif rows is not None:
            c.empty_state("No open tickets for this equipment.")


def _review(conv_id: str) -> None:
    c.open_conversation(conv_id)
    st.session_state["review_requested"] = True


def tickets_page() -> None:
    user = c.principal()
    if user is None:
        return
    if st.session_state.pop("review_requested", False):
        st.switch_page("views/assistant.py")
    c.top_bar("Tickets")
    equipment_id = c.current_equipment(user)
    c.page_header(
        "Tickets",
        "Tickets are drafted by the assistant and created only after you approve them. "
        "Ask in the assistant, for example: <i>« Prépare un ticket pour… »</i>",
    )
    pending = c.pending_tickets()
    if pending:
        st.markdown('<div class="md-h3">waiting for your approval</div>', unsafe_allow_html=True)
        for n, (conv_id, ticket) in enumerate(pending):
            left = c.seconds_left(ticket)
            with st.container(border=True, key=f"pending_{n}"):
                cols = st.columns([4, 1.4], vertical_alignment="center")
                cols[0].markdown(
                    f'<span class="md-k">{c.esc(ticket["equipment_id"])} · '
                    f"{left // 60}:{left % 60:02d} left</span> <b>{c.esc(ticket['title'])}</b>",
                    unsafe_allow_html=True,
                )
                cols[1].button(
                    "Review in chat",
                    key=f"review_{n}",
                    type="tertiary",
                    icon=":material/arrow_forward:",
                    on_click=_review,
                    args=(conv_id,),
                )
    cols = st.columns([2.2, 3.8], vertical_alignment="center")
    with cols[0]:
        equipment_id = c.equipment_picker(user, key="tickets")
    if not equipment_id:
        c.empty_state("Your account has no equipment permission.")
        return
    rows = _rows("open_tickets", equipment_id)
    if rows is None:
        return
    st.markdown(f'<div class="md-h3">open tickets · {len(rows)}</div>', unsafe_allow_html=True)
    if rows:
        _ticket_cards(rows)
    else:
        c.empty_state("No open tickets for this equipment.")


def platform_page() -> None:
    if c.principal() is None:
        return
    c.top_bar("Platform")
    c.page_header(
        "Platform",
        "Health of the services and the document revisions the assistant reads from.",
    )
    health = c.services_health()
    status = c.platform_status()
    if status is None:
        return
    docs = status.get("documents", [])
    active = [d for d in docs if d.get("revision_id")]
    required = [k for k, _, optional in c.SERVICE_LABELS if not optional]

    with st.container(key="kpis"):
        cols = st.columns(4)
        cols[0].metric(
            "active revisions", f"{len(active)}/{len(docs)}", help="PostgreSQL is the authority"
        )
        cols[1].metric(
            "text vectors", f"{sum(d['text_vectors'] for d in active):,}", help="Qdrant · text"
        )
        cols[2].metric(
            "figure vectors",
            f"{sum(d['visual_vectors'] for d in active):,}",
            help="Qdrant · figures",
        )
        cols[3].metric(
            "services up",
            f"{sum(health[k] for k in required)}/{len(required)}",
            help="API, PostgreSQL, Qdrant, MinIO (MLflow is optional)",
        )

    st.markdown('<div class="md-h3">services</div>', unsafe_allow_html=True)
    tiles = []
    for key, name, optional in c.SERVICE_LABELS:
        ok = health.get(key, False)
        state = "operational" if ok else "optional · stopped" if optional else "unavailable"
        tone = "g" if ok else "" if optional else "w"
        tiles.append(f'<div class="md-svc">{c.dot(tone)}{name}<span>{state}</span></div>')
    bucket_ok = bool(status.get("bucket_exists"))
    tiles.append(
        f'<div class="md-svc">{c.dot("g" if bucket_ok else "w")}bucket '
        f"{c.esc(str(status.get('bucket', '')))}<span>{'present' if bucket_ok else 'missing'}</span></div>"
    )
    st.markdown(f'<div class="md-svcg">{"".join(tiles)}</div>', unsafe_allow_html=True)

    st.markdown(
        f'<div class="md-h3">document revisions · {len(docs)}</div>', unsafe_allow_html=True
    )
    if not docs:
        c.empty_state("No document is readable with your access groups.")
        return
    _document_cards(docs)


def _document_cards(docs: list[dict[str, Any]]) -> None:
    """Documents as sheets on a shelf: a page thumbnail, the code and title, the revision stamp,
    and what the assistant indexed from it (text passages, figures). A click anywhere on the card
    opens the PDF (an invisible button covers the card). Every value is escaped."""
    for n, d in enumerate(docs):
        active = bool(d.get("revision_id"))
        document_id = str(d.get("document_id", ""))
        title = str(d.get("title", ""))
        revision = str(d.get("active_revision") or "") if active else ""
        state = f"{c.dot('g')}active revision" if active else f"{c.dot('w')}no active revision"
        stamp = f'<span class="md-doc-rev">rev {c.esc(revision)}</span>' if revision else ""
        with st.container(key=f"mddoc_card_{n}{'' if active else '_off'}"):
            st.button(
                f"Open {document_id}",
                key=f"mddoc_open_{n}",
                help=None if active else "No active revision to read",
                disabled=not active,
                on_click=_open_document,
                args=(document_id, title, revision),
            )
            st.markdown(
                '<div class="md-doc">'
                '<div class="md-doc-sheet" aria-hidden="true">'
                "<i></i><i></i><i></i><i></i><i></i><span>PDF</span></div>"
                '<div class="md-doc-main">'
                f'<div class="md-doc-id">{c.esc(document_id)}</div>'
                f'<div class="md-doc-title">{c.esc(title)}</div>'
                f'<div class="md-doc-meta">{stamp}<span class="md-doc-state">{state}</span></div>'
                "</div>"
                '<dl class="md-doc-idx">'
                f"<div><dd>{int(d.get('text_vectors') or 0):,}</dd><dt>passages</dt></div>"
                f"<div><dd>{int(d.get('visual_vectors') or 0):,}</dd><dt>figures</dt></div>"
                "</dl></div>",
                unsafe_allow_html=True,
            )
    opened = st.session_state.pop("_open_document", None)
    if opened:
        _document_viewer(*opened)


def _open_document(document_id: str, title: str, revision: str) -> None:
    st.session_state["_open_document"] = (document_id, title, revision)


# `token` and `revision` are only cache keys (per user, per revision). They must not get a
# leading `_`, because Streamlit does not hash such arguments.
@st.cache_data(ttl=300, show_spinner=False, max_entries=4)
def _cached_pdf(_api: Any, token: str | None, document_id: str, revision: str) -> bytes:  # noqa: ARG001
    """PDF bytes per session token (so per user's access) and revision, kept 5 min."""
    data: bytes = _api.document_pdf(document_id)
    return data


@st.cache_data(ttl=300, show_spinner=False, max_entries=8)
def _cached_pages(_api: Any, token: str | None, document_id: str, revision: str) -> list[bytes]:
    """Every page rendered to PNG (about 144 dpi), in order, kept 5 min per user and revision."""
    import pymupdf

    data = _cached_pdf(_api, token, document_id, revision)
    with pymupdf.open(stream=data, filetype="pdf") as doc:  # type: ignore[no-untyped-call]
        zoom = pymupdf.Matrix(2, 2)  # type: ignore[no-untyped-call]
        return [page.get_pixmap(matrix=zoom).tobytes("png") for page in doc]


@st.dialog("Document", width="medium")
def _document_viewer(document_id: str, title: str, revision: str) -> None:
    """The document's active revision as one continuous scroll of all its pages, with a download
    of the source PDF."""
    token = st.session_state.get("session_token")
    try:
        with st.spinner("Opening the document…"):
            pages = _cached_pages(c.api(), token, document_id, revision)
            pdf = _cached_pdf(c.api(), token, document_id, revision)
    except ApiError as exc:
        c._show_api_error(exc, "Could not open the document")
        return
    count = len(pages)
    with st.container(
        key="mdviewer_nav", horizontal=True, vertical_alignment="center", gap="small"
    ):
        st.markdown(
            '<div class="md-viewer-head">'
            f'<span class="md-doc-title" title="{c.esc(title)}">{c.esc(title)}</span>'
            '<span class="md-viewer-meta">'
            f'<span class="md-doc-id">{c.esc(document_id)}</span>'
            f'<span class="md-doc-rev">rev {c.esc(revision)}</span>'
            f"<span>{count} page{'s' if count != 1 else ''}</span></span></div>",
            unsafe_allow_html=True,
        )
        st.download_button(
            "Download PDF",
            data=pdf,
            file_name=f"{re.sub(r'[^A-Za-z0-9._-]', '_', f'{document_id}-rev{revision}')}.pdf",
            mime="application/pdf",
            icon=":material/download:",
            key="mdviewer_dl",
        )
    with st.container(key="mdviewer_page"):
        st.image(pages)
