"""Assistant page: one conversation with the manuals.

Each assistant message keeps the API's ``final`` result, so its route, trace, citations, sources
and buttons are rebuilt identically on every rerun.
"""

from __future__ import annotations

import re
import time
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal

import streamlit as st

from gridsight.ui import common as c
from gridsight.ui import jobs
from gridsight.ui.api_client import ApiError
from gridsight.ui.registry import split_description

if TYPE_CHECKING:
    from gridsight.security.auth import Principal

ASSISTANT_AVATAR = ":material/dns:"
CITATION_RE = re.compile(
    r"\[DOC:\s*(?P<doc>[^\]\s]+)\s+REV:\s*(?P<rev>[^\]\s]+)\s+"
    r"PAGE:\s*(?P<page>\d+)\s+ELEM:\s*(?P<elem>[^\]\s]+)\]"
)

# kind -> (badge label, material icon, badge colour)
BadgeColor = Literal["gray", "orange"]
ROUTES: dict[str, tuple[str, str, BadgeColor]] = {
    "answer": ("Manuals", ":material/description:", "gray"),
    "none": ("Manuals", ":material/search:", "gray"),
    "history": ("History · MCP", ":material/history:", "gray"),
    "ticket": ("Ticket · MCP", ":material/confirmation_number:", "gray"),
    "clarify": ("Clarification", ":material/help:", "gray"),
    "blocked": ("Safety check", ":material/block:", "orange"),
    "error": ("Not answered", ":material/cloud_off:", "gray"),
    "stopped": ("Stopped", ":material/stop_circle:", "gray"),
}

# French quick replies (they are sent as prompts).
CLARIFY_REPLIES: tuple[str, ...] = (
    "Un défaut est visible sur une image EL",
    "Un point chaud apparaît en thermographie",
    "La production a chuté",
)
NO_EVIDENCE_REPLIES: dict[str, str] = {
    "Défauts visibles en électroluminescence": c.DEFAULT_SAMPLE_QUERY,
    "Dégradation induite par potentiel (PID)": c.SAMPLE_QUERIES[1][2],
}


# ------------------------------------------------------------------------------ result shape


def kind_of(msg: dict[str, Any]) -> str:
    """What the assistant did, from the API's intent (or the result's shape if absent)."""
    if msg.get("stopped"):
        return "stopped"
    result = msg.get("result")
    if result is None:
        return "error"
    if result.get("blocked"):
        return "blocked"
    intent = result.get("intent")
    if intent == "clarify":
        return "clarify"
    if intent == "mcp_history":
        return "history"
    if intent == "ticket_draft" or (intent is None and result.get("pending_approval")):
        return "ticket"
    return "answer" if result.get("evidence") else "none"


def _citations(answer: str) -> list[str]:
    seen: list[str] = []
    for m in CITATION_RE.finditer(answer):
        if m.group(0) not in seen:
            seen.append(m.group(0))
    return seen


def with_citation_pills(answer: str, evidence: list[dict[str, Any]], msg_index: int = 0) -> str:
    """Each full citation becomes a small emerald chip ``n · p.42`` (markdown badge).

    The number is the source card's number when the cited element is among the sources; such a
    chip links to ``#src-<msg>-<n>``, an anchor inside that card's evidence, so a click scrolls to
    the card and the browser opens its <details>. No raw HTML is produced: the answer is rendered
    by st.markdown without unsafe_allow_html.
    """
    index = {e["element_id"]: i + 1 for i, e in enumerate(evidence)}
    extra: dict[str, int] = {}

    def pill(m: re.Match[str]) -> str:
        elem = m.group("elem")
        badge = f":green-badge[{index.get(elem, 0)} · p.{m.group('page')}]"
        if elem in index:
            return f" [{badge}](#src-{msg_index}-{index[elem]})"
        n = extra.setdefault(elem, len(evidence) + len(extra) + 1)
        return f" :green-badge[{n} · p.{m.group('page')}]"

    return CITATION_RE.sub(pill, answer)


def trace_label(msg: dict[str, Any]) -> str:
    kind = kind_of(msg)
    secs = f"{msg.get('elapsed', 0.0):.1f} s"
    result = msg.get("result") or {}
    calls = result.get("model_calls", 0)
    calls_txt = f"{calls} model call{'s' if calls != 1 else ''}"
    report = result.get("citation_report") or {}
    if kind == "blocked":
        return f"Blocked by the safety check · {secs}"
    if kind == "error":
        return f"The assistant could not answer · {secs}"
    if kind == "stopped":
        return f"Stopped by you · {secs}"
    if kind == "clarify":
        return f"Needs more detail · {secs}"
    if kind == "none":
        return f"No evidence found · declined · {secs}"
    if kind == "ticket":
        return f"Drafted a ticket · nothing written yet · {secs}"
    if kind == "history":
        return f"Read the maintenance registry · {secs} · {calls_txt}"
    total = report.get("total_citations", 0)
    if total and report.get("is_valid"):
        return f"Searched the manuals, verified every citation · {secs} · {calls_txt}"
    if total:
        # A check can fail on unsupported technical claims even when every citation resolves.
        issues = report.get("invalid_count", 0) + len(report.get("unsupported_claims", []))
        noun = "issue" if issues == 1 else "issues"
        return f"Searched the manuals, {issues or 'some'} grounding {noun} to review · {secs}"
    return f"Searched the manuals · {secs} · {calls_txt}"


TraceStep = tuple[bool, str, str]  # (done, step, value)


def _trace_steps(msg: dict[str, Any]) -> list[TraceStep]:
    """The workflow steps behind one answer, from the stored API result."""
    kind = kind_of(msg)
    result = msg.get("result") or {}
    if kind == "error":
        return [(False, "Request", str(msg.get("error", "failed")))]
    if kind == "stopped":
        return [(False, "Request", "stopped by you before the answer was checked")]
    if kind == "blocked":
        reason = result.get("refusal_reason") or "blocked"
        return [(True, "Safety check", f"blocked · {reason}"), (False, "Search", "not run")]
    route = {
        "answer": "manuals",
        "none": "manuals",
        "history": "history (MCP)",
        "ticket": "ticket (MCP)",
        "clarify": "ask for detail",
    }[kind]
    steps: list[TraceStep] = [(True, "Safety check", "passed"), (True, "Routing", route)]
    evidence = result.get("evidence", [])
    if kind in ("answer", "none", "history"):
        counts: dict[str, int] = {}
        for e in evidence:
            label = c.MATCH_TYPE_LABELS.get(e.get("match_type", ""), e.get("match_type", ""))
            counts[label] = counts.get(label, 0) + 1
        found = " · ".join(f"{k} {v}" for k, v in counts.items()) or "no passage kept"
        steps.append((True, "Search", f"{len(evidence)} passages · {found}"))
    if result.get("model_calls"):
        steps.append((True, "Answer", f"{result['model_calls']} model call(s)"))
    report = result.get("citation_report")
    if report:
        valid = f"{report['valid_count']} / {report['total_citations']} valid"
        steps.append((True, "Citation check", valid))
    if kind == "ticket" and result.get("pending_approval"):
        steps.append((False, "Approval", "waiting for you · single use"))
    return steps


def _trace_html(msg: dict[str, Any]) -> str:
    """One row per step: label on the left, value pinned right. Every value is escaped."""
    rows = "".join(
        f'<li class="{"" if done else "md-run"}"><span class="md-s"></span>'
        f'<span class="md-k2">{c.esc(step)}</span><code>{c.esc(value)}</code></li>'
        for done, step, value in _trace_steps(msg)
    )
    return f'<ul class="md-tl">{rows}</ul>'


# ------------------------------------------------------------------------------ tickets


def _propose(msg: dict[str, Any], equipment_id: str, title: str, description: str) -> None:
    try:
        proposal = c.api().propose_ticket(equipment_id, title, description)
    except ApiError as exc:
        if exc.status == 401:
            c._show_api_error(exc, "Ticket not drafted")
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


def _draft_from_answer(msg: dict[str, Any]) -> None:
    """Step 1 of the two-step approval, from an answer: a proposal bound to this content."""
    equipment_id = msg["equipment_id"]
    question = msg.get("question", "").strip() or "Inspection photo"
    refs = _citations((msg.get("result") or {}).get("answer", ""))
    title = f"{equipment_id} : {question}"[:200]
    description = f"Demande du technicien : {question}"
    if refs:
        description += "\n\nRéférences : " + " ".join(refs)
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
            c._show_api_error(exc, "Ticket not created")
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


# ------------------------------------------------------------------------------ messages


def _queue_prompt(prompt: str) -> None:
    st.session_state["pending_prompt"] = prompt


def _quick_reply(widget_key: str) -> None:
    value = st.session_state.get(widget_key)
    if value:
        st.session_state["pending_prompt"] = value
        st.session_state[widget_key] = None


def _source_card(i: int, n: int, el: dict[str, Any]) -> str:
    """A native <details> card: the browser expands it in place, without a Streamlit rerun.

    Cards of one answer share a ``name``, so opening one closes the others (accordion).
    Every API value is escaped.
    """
    channel = c.MATCH_TYPE_LABELS.get(el.get("match_type", ""), el.get("match_type", ""))
    plain = re.sub(r"[*_`#|>]+", " ", el.get("content_text", ""))
    snippet = " ".join(plain.split())[:80] or el["element_id"]
    doc, page, elem = el["document_id"], str(el["page_number"]), el["element_id"]
    figure = (
        f'<p class="md-src-fig">{c.dot("g")}figure {n} is shown below the sources</p>'
        if el.get("has_asset")
        else ""
    )
    return (
        f'<details class="md-src" name="src-{i}">'
        f'<summary><span class="md-n"><i>{n}</i>{c.esc(channel)}</span>'
        f"<b>{c.esc(snippet)}</b><small>{c.esc(doc)} · p.{c.esc(page)}</small></summary>"
        # the jump marker sits outside .md-src-body (whose slide-in transform would make it the
        # marker's reference box) but still inside <details>, so the browser opens the card
        f'<span class="md-src-anchor" id="src-{i}-{n}"></span>'
        f'<div class="md-src-body"><div class="md-cite">[DOC: {c.esc(doc)} · PAGE: {c.esc(page)}'
        f" · ELEM: {c.esc(elem)}]</div>"
        f'<div class="md-excerpt">{c.esc(el.get("content_text", ""))}</div>{figure}</div>'
        "</details>"
    )


def _sources(i: int, evidence: list[dict[str, Any]]) -> None:
    cards = "".join(_source_card(i, n, el) for n, el in enumerate(evidence, start=1))
    st.markdown(f'<div class="md-srcs">{cards}</div>', unsafe_allow_html=True)
    for n, el in enumerate(evidence, start=1):
        if el.get("has_asset"):
            _figure(i, n, el)


def _figure(i: int, n: int, el: dict[str, Any]) -> None:
    """A cited figure shown in the thread (through the API, which checks access)."""
    data, err = c.figure_bytes(el["document_id"], el["element_id"])
    with st.container(key=f"fig_{i}_{n}"):
        if data is None:
            c.card("neutral", "Figure unavailable", c.esc(err or ""))
            return
        st.image(data, width="stretch")
        st.markdown(
            f'<div class="md-figcap"><span><i>{n}</i>{c.esc(el["element_id"])} · '
            f"{c.esc(el['document_id'])} · page {c.esc(str(el['page_number']))}</span>"
            "<span>reference from the manual</span></div>",
            unsafe_allow_html=True,
        )


def _verified_card(report: dict[str, Any] | None) -> None:
    if not report:
        return
    total = report["total_citations"]
    if total == 0:
        c.card(
            "neutral",
            "No citations in this answer",
            "Nothing in it is tied to a page of the manuals: check it before acting on it.",
        )
    elif report["is_valid"]:
        c.card(
            "ok",
            f'<span class="md-shield"></span><b>{total} citation{"s" if total != 1 else ""} '
            "verified</b>",
            "Each points to a real element on the right page of the active revision.",
        )
    else:
        issues = "".join(
            f"<li><code>{c.esc(str(x.get('citation', '')))}</code> "
            f"{c.esc(str(x.get('status', '')))} · {c.esc(str(x.get('details', '')))}</li>"
            for x in report.get("invalid_citations", [])
        ) + "".join(
            f"<li>code <code>{c.esc(str(x.get('code', '')))}</code> in "
            f"<code>{c.esc(str(x.get('citation', '')))}</code> · {c.esc(str(x.get('reason', '')))}</li>"
            for x in report.get("unsupported_claims", [])
        )
        c.card(
            "warm",
            f"{c.dot('w')}<b>{report['valid_count']} of {total} citations verified</b>",
            "Some citations or technical claims could not be matched to the active revision."
            + (f'<ul class="md-issues">{issues}</ul>' if issues else ""),
        )


def _action_bar(i: int, msg: dict[str, Any], user: Principal) -> None:
    answer = (msg.get("result") or {}).get("answer", "")
    with st.container(key=f"acts_{i}"):
        cols = st.columns([1, 4.4], vertical_alignment="center")
        with cols[0].popover(":material/content_copy: Copy"):
            st.code(answer, language=None, wrap_lines=True)
        can_ticket = user.can(msg["equipment_id"], "ticket_create") and not msg.get("ticket")
        if can_ticket and cols[1].button(
            "Draft a ticket from this",
            key=f"mkticket_{i}",
            icon=":material/confirmation_number:",
            type="secondary",
        ):
            _draft_from_answer(msg)
            st.rerun()


def render_user(i: int, msg: dict[str, Any]) -> None:
    with st.chat_message("user"), st.container(key=f"umsg_{i}"):
        if msg.get("images"):
            st.image([data for _, data in msg["images"]], width=88)
        if msg.get("text"):
            st.markdown(msg["text"])


def render_assistant(i: int, msg: dict[str, Any], user: Principal) -> None:
    kind = kind_of(msg)
    result = msg.get("result") or {}
    label, icon, color = ROUTES[kind]
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR), st.container(key=f"amsg_{i}"):
        st.badge(label, icon=icon, color=color)
        with st.status(trace_label(msg), state="complete", expanded=False):
            st.markdown(_trace_html(msg), unsafe_allow_html=True)

        evidence = result.get("evidence", [])
        if kind == "error":
            c.card("neutral", "The assistant could not answer", c.esc(msg.get("error", "")))
        elif kind == "stopped":
            c.card(
                "neutral",
                "Stopped",
                "You stopped this answer before it was checked, so nothing is shown. "
                "Ask again to get a verified answer.",
            )
        elif kind == "blocked":
            c.card(
                "warm",
                '<span class="md-ban"></span><span class="md-k">request blocked before any search</span>',
                c.esc(result.get("answer", "")),
                f"rule · {c.esc(result.get('refusal_reason', '') or 'safety guard')}",
            )
        elif kind == "clarify":
            st.markdown(result.get("answer", ""))
            st.pills(
                "Quick replies",
                CLARIFY_REPLIES,
                key=f"qr_{i}",
                label_visibility="collapsed",
                on_change=_quick_reply,
                args=(f"qr_{i}",),
            )
        elif kind == "none":
            st.markdown(result.get("answer", ""))
            st.pills(
                "Quick replies",
                list(NO_EVIDENCE_REPLIES.values()),
                key=f"qr_{i}",
                format_func=lambda p: next(k for k, v in NO_EVIDENCE_REPLIES.items() if v == p),
                label_visibility="collapsed",
                on_change=_quick_reply,
                args=(f"qr_{i}",),
            )
        elif kind == "ticket":
            answer = result.get("answer", "")
            # The approval card shows the proposal itself; keep the API's closing sentence.
            st.markdown(answer.split("\n\n")[-1] if msg.get("ticket") else answer)
            render_ticket(i, msg, user)
        else:  # answer or history
            if msg.get("had_images"):
                st.caption(
                    ":material/info: Matching figures are references from the manual, "
                    "not a diagnosis of your photo."
                )
            st.markdown(with_citation_pills(result.get("answer", ""), evidence, i))
            _verified_card(result.get("citation_report"))
            if evidence:
                _sources(i, evidence)
            if kind == "history":
                st.page_link(
                    "views/history.py", label="Open the full history", icon=":material/history:"
                )
            _action_bar(i, msg, user)
            render_ticket(i, msg, user)


# ------------------------------------------------------------------------------ asking


def ask(question: str, images: list[tuple[str, bytes]], equipment_id: str) -> None:
    """Send a question as a background job: it keeps running if the user leaves the page."""
    c.remember_conversation(question)
    c.messages().append({"role": "user", "text": question, "images": images})
    jobs.start(st.session_state["conversation_id"], question, images, equipment_id)
    jobs.collect()  # an instant answer (refusal, clarification) is stored right away
    st.rerun()


@st.fragment(run_every=0.6)
def _live_answer(conv_id: str) -> None:
    """The answer being written for this conversation: the step running now, the steps done
    (inside the status), and the unverified draft. Only this fragment reruns while it runs."""
    job = jobs.jobs().get(conv_id)
    if job is None:
        return
    if not job.running:
        st.rerun(scope="app")  # the app stores the answer (jobs.collect) and shows it
    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR), st.container(key="live_answer"):
        st.badge("Working", icon=":material/progress_activity:", color="gray")
        # Not a `with` block: leaving one marks the status complete (✓) on every refresh. It
        # stays a spinner here; the ✓ belongs to the stored answer once it is done.
        status = st.status(f"{job.stage}…", state="running", expanded=False)
        for stage in job.stages:
            status.markdown(f'<div class="md-stage">{c.esc(stage)}</div>', unsafe_allow_html=True)
        if job.draft and not job.stopping:
            # Unverified until the citation check: plain markdown, replaced by the answer.
            st.markdown(job.draft)


# ------------------------------------------------------------------------------ page


def _greeting(user: Principal, equipment_id: str) -> None:
    hour = datetime.now().astimezone().hour  # local time of the machine running the UI
    hello = "Good morning" if hour < 12 else "Good afternoon" if hour < 18 else "Good evening"
    st.markdown(
        f'<div class="md-hello"><div class="md-mark"></div>'
        f"<h1>{hello}, <em>{c.esc(user.username)}</em>.</h1>"
        f"<p>Ask about alerts, components or procedures on <b>{c.esc(equipment_id or 'your equipment')}</b>."
        " Every answer cites the exact page it comes from.</p></div>",
        unsafe_allow_html=True,
    )
    with st.container(key="suggest"):
        for row in (c.SAMPLE_QUERIES[:2], c.SAMPLE_QUERIES[2:]):
            for col, (icon, title, prompt) in zip(st.columns(2), row, strict=True):
                col.button(
                    f"**{title}**\n\n{prompt}",
                    key=f"sample_query_{title}",
                    icon=icon,
                    width="stretch",
                    on_click=_queue_prompt,
                    args=(prompt,),
                )


def _context_bar(user: Principal) -> str:
    status = c.platform_status() or {}
    docs = [d for d in status.get("documents", []) if d.get("revision_id")]
    with st.container(key="ctxbar"):
        cols = st.columns([1.3, 1.3, 2.4], vertical_alignment="center")
        with cols[0]:
            equipment_id = c.equipment_picker(user, key="chat")
        with cols[1], st.popover(f":material/description: All manuals ({len(docs)})"):
            st.markdown(
                '<div class="md-ph">searched for every question</div>', unsafe_allow_html=True
            )
            if docs:
                st.markdown(
                    "".join(
                        f'<div class="md-opt"><b>{c.esc(d["title"])}</b>'
                        f"<small>{c.esc(d['document_id'])} · rev "
                        f"{c.esc(str(d['active_revision']))}</small></div>"
                        for d in docs
                    ),
                    unsafe_allow_html=True,
                )
            else:
                st.caption("No active manual is readable with your access groups.")
            st.caption("The assistant reads every active manual your access groups allow.")
        with cols[2]:
            st.markdown(
                f'<div class="md-model">{c.dot("g")}local model · Ollama</div>',
                unsafe_allow_html=True,
            )
    error = st.session_state.get("composer_error")
    if error:
        c.card("neutral", "Photos not sent", c.esc(error))
    st.caption(
        "Answers come only from your manuals and are checked before you see them. "
        "GridSight never writes to equipment."
    )
    return equipment_id


def render_page() -> None:
    user = c.principal()
    if user is None:  # the entry script shows the login page instead
        return
    c.top_bar("Assistant")

    conv_id = st.session_state.get("conversation_id")
    busy = jobs.running(conv_id) is not None
    submitted = st.chat_input(
        "Writing the answer…" if busy else "Posez votre question sur l'équipement…",
        accept_file="multiple",
        file_type=list(c.ALLOWED_IMAGE_EXTENSIONS),
        key="composer",
        disabled=busy,
    )
    if busy:
        # Claude-style: while an answer is written, the send button becomes a stop square.
        with st.bottom:
            st.button(
                "Stop",
                key="stop_query",
                icon=":material/stop:",
                help="Stop this answer",
                on_click=jobs.stop,
                args=(conv_id,),
            )

    question: str | None = None
    images: list[tuple[str, bytes]] = []
    if submitted is not None:
        question = (submitted.text or "").strip()
        images, errors = c.validate_uploaded_images(list(submitted.files or []))
        if len(images) > c.MAX_IMAGES:
            errors.append(f"Up to {c.MAX_IMAGES} photos per question ({len(images)} attached).")
        if errors:
            st.session_state["composer_error"] = " · ".join(errors)
            question = None
        elif not question and not images:
            question = None
        else:
            st.session_state.pop("composer_error", None)
    elif "pending_prompt" in st.session_state and not busy:
        question = st.session_state.pop("pending_prompt")

    thread = c.messages()
    if not thread and question is None:  # the greeting gives way as soon as a question is sent
        _greeting(user, c.current_equipment(user))
    for i, msg in enumerate(thread):
        if msg["role"] == "user":
            render_user(i, msg)
        else:
            render_assistant(i, msg, user)
    if busy and conv_id:
        _live_answer(conv_id)

    equipment_id = c.current_equipment(user)
    if question is not None:
        ask(question, images, equipment_id)
    _context_bar(user)
