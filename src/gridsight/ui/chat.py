"""Assistant page: one conversation with the manuals.

Each assistant message keeps the API's ``final`` result, so its route, trace, citations, sources
and buttons are rebuilt identically on every rerun.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal

import streamlit as st

from gridsight.ui import common as c
from gridsight.ui import jobs
from gridsight.ui.api_client import ApiError
from gridsight.ui.evidence import render_sources, render_verification, with_citation_pills
from gridsight.ui.ticket_approval import draft_from_answer, render_ticket

if TYPE_CHECKING:
    from gridsight.security.auth import Principal

ASSISTANT_AVATAR = ":material/dns:"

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

# Quick replies (they are sent as prompts).
CLARIFY_REPLIES: tuple[str, ...] = (
    "A defect is visible on an EL image",
    "A hotspot shows up in thermography",
    "The energy yield has dropped",
)
NO_EVIDENCE_REPLIES: dict[str, str] = {
    "Defects visible in electroluminescence": c.DEFAULT_SAMPLE_QUERY,
    "Potential induced degradation (PID)": c.SAMPLE_QUERIES[1][2],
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
    if intent in ("mcp_history", "open_tickets"):
        return "history"
    if intent == "ticket_draft" or (intent is None and result.get("pending_approval")):
        return "ticket"
    return "answer" if result.get("evidence") else "none"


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


# ------------------------------------------------------------------------------ messages


def _queue_prompt(prompt: str) -> None:
    st.session_state["pending_prompt"] = prompt


def _quick_reply(widget_key: str) -> None:
    value = st.session_state.get(widget_key)
    if value:
        st.session_state["pending_prompt"] = value
        st.session_state[widget_key] = None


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
            draft_from_answer(msg)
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
        elif kind == "clarify" and result.get("clarify_reason") == "equipment":
            # Defect quick replies do not answer "which equipment?": point at the picker.
            st.markdown(result.get("answer", ""))
            st.caption(":material/dns: Pick the equipment below the conversation, then ask again.")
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
            render_verification(result.get("citation_report"))
            if evidence:
                render_sources(i, evidence)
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


def _model_label(providers: list[str] | None) -> str:
    """Who writes the answers: people must know when a question leaves for a cloud provider."""
    if not providers:
        return ""
    first = providers[0]
    label = "local model · Ollama" if first == "ollama" else f"cloud model · {first.capitalize()}"
    return f'<div class="md-model">{c.dot("g")}{c.esc(label)}</div>'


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
            st.markdown(_model_label(status.get("answer_providers")), unsafe_allow_html=True)
    error = st.session_state.get("composer_error")
    if error:
        c.card("neutral", "Not sent", c.esc(error))
    hint = st.session_state.get("composer_hint")
    if hint:
        st.caption(f":material/mic: {hint}")
    st.caption(
        "Answers come only from your manuals and are checked before you see them. "
        "GridSight never writes to equipment."
    )
    return equipment_id


def _transcribe_into_composer(typed: str, images: list[tuple[str, bytes]], audio: Any) -> None:
    """Put the recording's transcript in the composer for the user to check, then rerun.

    It is not sent as is: a misheard equipment code would change the whole answer. Photos
    attached to the recording wait in the session and go with the checked question.
    """
    try:
        heard = c.api().transcribe(audio.getvalue(), audio.type or "audio/wav")
    except ApiError as exc:
        st.session_state["composer_error"] = c.describe_api_error(exc, "Voice message")
        heard = ""
    else:
        st.session_state.pop("composer_error", None)
        st.session_state["composer_hint"] = "Check the transcript, then press Enter to send it." + (
            f" {len(images)} photo(s) will go with it." if images else ""
        )
    st.session_state["composer_transcript"] = f"{typed} {heard}".strip()
    if images:
        st.session_state["voice_images"] = images
    st.rerun()


def render_page() -> None:
    user = c.principal()
    if user is None:  # the entry script shows the login page instead
        return
    c.top_bar("Assistant")

    conv_id = st.session_state.get("conversation_id")
    busy = jobs.running(conv_id) is not None
    # A transcript waits in the composer for the user to check it; the widget's value can only
    # be set before the widget is drawn, hence the hand-over through another key.
    transcript = st.session_state.pop("composer_transcript", None)
    if transcript is not None:
        st.session_state["composer"] = transcript
    submitted = st.chat_input(
        "Writing the answer…" if busy else "Ask a question about the equipment…",
        accept_file="multiple",
        file_type=list(c.ALLOWED_IMAGE_EXTENSIONS),
        accept_audio=True,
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
        images += st.session_state.pop("voice_images", [])  # sent along with a recording
        st.session_state.pop("composer_hint", None)
        if submitted.audio is not None and not errors:
            _transcribe_into_composer(question, images, submitted.audio)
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
