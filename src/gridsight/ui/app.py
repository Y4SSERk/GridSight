"""Streamlit user interface for the GridSight decision support system.

A thin client of the GridSight API (`GRIDSIGHT_API_URL`): it holds no models, database
connections or secrets, so the models are loaded once, in the API process.

This entry script injects the theme, gates everything behind the login, draws the sidebar
(pages, new / recent conversations, service status, account) and runs the selected page from
``views/``. Shared helpers live in ``common.py``; the conversation in ``chat.py``, with its
evidence display in ``evidence.py`` and its ticket approval in ``ticket_approval.py``; the
History, Tickets and Platform pages in ``registry.py``.
"""

from __future__ import annotations

import contextlib
import re

import streamlit as st

from gridsight.ui import common as c
from gridsight.ui import jobs
from gridsight.ui.api_client import ApiError

# Visual theme lives in style.css (kept out of the Python code), injected once per run.
CUSTOM_CSS = f"<style>{(c.UI_DIR / 'style.css').read_text(encoding='utf-8')}</style>"


def render_login() -> None:
    """Authenticate through the API (scrypt-hashed accounts); no anonymous access."""
    _, mid, _ = st.columns([1, 1.15, 1])
    with mid, st.container(key="login"):
        st.markdown(
            '<div class="md-login-head"><div class="md-mark"></div><h1>GridSight</h1>'
            "<p>Answers from your PV inspection and O&M references, every one cited.</p></div>",
            unsafe_allow_html=True,
        )
        notice = st.session_state.pop("login_notice", None)
        if notice:
            c.card("warm", c.esc(notice))
        with st.form("login", border=True):
            username = st.text_input("Username", autocomplete="username")
            password = st.text_input("Password", type="password", autocomplete="current-password")
            submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
        if submitted:
            try:
                token = c.api().login(username, password, c.visitor_ip())
                st.session_state["session_token"] = token
                principal = c.api().me()
            except ApiError as exc:
                st.session_state.pop("session_token", None)
                if exc.status == 429:
                    # Locked out from this machine: say so, or a correct password looks wrong too.
                    c.card(
                        "warm",
                        "Too many failed attempts: sign-in is locked from this device.",
                        c.esc(f"Try again later ({exc.detail})."),
                    )
                elif exc.status == 0:
                    c.card(
                        "neutral",
                        "The GridSight API is not reachable.",
                        "Start it first: <code>uv run uvicorn gridsight.api.app:app "
                        "--port 8000</code>",
                    )
                else:
                    c.card("neutral", "Invalid username or password.")
            else:
                st.session_state["principal"] = principal
                st.rerun()
        st.caption(
            "5 failed attempts in 15 min lock this device for a while. Accounts are provisioned "
            "by an administrator: `uv run gridsight set-password <user>`."
        )


def _health_status() -> None:
    """Service status that expands in place in the sidebar (native <details>, no rerun)."""
    health = c.services_health()
    required = [k for k, _, optional in c.SERVICE_LABELS if not optional]
    down = [k for k in required if not health.get(k)]
    label = (
        "All systems operational"
        if not down
        else f"{len(down)} service{'s' if len(down) > 1 else ''} unavailable"
    )
    rows = []
    for key, name, optional in c.SERVICE_LABELS:
        ok = health.get(key, False)
        state = "operational" if ok else "optional · stopped" if optional else "unavailable"
        rows.append(
            f'<div class="md-row">{c.dot("g" if ok else "" if optional else "w")}'
            f"{name}<span>{state}</span></div>"
        )
    st.markdown(
        f'<details class="md-sys{" md-sys-down" if down else ""}">'
        f'<summary><span class="md-sys-ic"></span>{label}<span class="md-sys-chev"></span></summary>'
        '<div class="md-sys-body"><div class="md-ph">refreshed every 30 s'
        f"</div>{''.join(rows)}</div></details>",
        unsafe_allow_html=True,
    )


# Equipment permissions as people read them (unknown ones are shown as stored).
PERMISSION_LABELS = {
    "read": "Read",
    "ticket_create": "Create tickets",
    "ticket_approve": "Approve tickets",
}


def _account_popover() -> None:
    user = c.principal()
    if user is None:
        return
    # Claude-style account row: escaped markup (avatar, name, role, chevron) with the popover
    # button laid invisibly over it (CSS), so the whole row opens the account menu.
    # Letters only ("a.martin" -> "AM", "tech-01" -> "T"): a digit initial reads as a letter.
    words = re.findall(r"[^\W\d_]+", user.username)
    initials = "".join(w[0] for w in words[:2]).upper() or user.username[:1].upper()
    st.markdown(
        f'<div class="md-acct"><span class="md-av">{c.esc(initials)}</span>'
        f'<span class="md-acct-t"><b>{c.esc(user.username)}</b><small>{c.esc(user.role)}</small>'
        '</span><span class="md-acct-chev"></span></div>',
        unsafe_allow_html=True,
    )
    with st.popover("Account", width="stretch"):
        groups = "".join(f'<span class="md-am-chip">{c.esc(g)}</span>' for g in user.access_groups)
        equipment = "".join(
            f'<div class="md-am-eq"><b>{c.esc(eq)}</b><span>'
            + "".join(
                f'<span class="md-am-chip">{c.esc(PERMISSION_LABELS.get(p, p))}</span>'
                for p in perms
            )
            + "</span></div>"
            for eq, perms in sorted(user.equipment_permissions.items())
        )
        st.markdown(
            '<div class="md-am-head">'
            f'<span class="md-av">{c.esc(initials)}</span><span class="md-am-who">'
            f"<b>{c.esc(user.username)}</b><small>{c.esc(user.role)}</small></span></div>"
            + (
                f'<div class="md-am-sec"><div class="md-am-label">Access groups</div>'
                f'<div class="md-am-chips">{groups}</div></div>'
                if groups
                else ""
            )
            + (
                f'<div class="md-am-sec"><div class="md-am-label">Equipment</div>{equipment}</div>'
                if equipment
                else ""
            ),
            unsafe_allow_html=True,
        )
        _telegram_link()
        if st.button("Log out", key="btn_logout", icon=":material/logout:", type="tertiary"):
            with contextlib.suppress(ApiError):  # the session is dropped locally either way
                c.api().logout()
            c.end_session()
            st.rerun()


def _telegram_link() -> None:
    """Link the user's Telegram account: a one-time code to send to the bot."""
    if st.button("Link Telegram", key="btn_telegram", icon=":material/send:", type="tertiary"):
        try:
            st.session_state["telegram_code"] = c.api().telegram_link_code()
        except ApiError as exc:
            st.session_state["telegram_code"] = None
            st.caption(
                "Telegram is not enabled on this server."
                if exc.status == 404
                else f"Could not get a code: {exc.detail}"
            )
    code = st.session_state.get("telegram_code")
    if code:
        minutes = code["expires_in_seconds"] // 60
        bot = f" @{c.esc(code['bot_username'])}" if code.get("bot_username") else ""
        st.caption(
            f"In Telegram, send **/link {c.esc(code['code'])}** to the GridSight bot{bot} "
            f"within {minutes} minutes."
        )
        if code.get("link"):
            st.link_button("Open in Telegram", code["link"], icon=":material/open_in_new:")


def render_sidebar(assistant: st.Page, on_assistant: bool = True) -> None:
    with st.sidebar:
        # "+ New chat" row at the top of the sidebar, above the pages (Claude-style; CSS order)
        with st.container(key="new_chat_row"):
            if st.button(
                "New chat",
                key="btn_new_chat_top",
                type="tertiary",
                icon=":material/add:",
                width="stretch",
            ):
                c.new_conversation()
                st.switch_page(assistant)
        # "Recent" header; its + (new conversation) only shows while the header is hovered
        with st.container(key="recent_head", horizontal=True, vertical_alignment="center"):
            st.markdown('<div class="md-sh">Recent</div>', unsafe_allow_html=True)
            if st.button(
                "",
                key="btn_new_chat",
                type="tertiary",
                icon=":material/add:",
                help="New conversation",
            ):
                c.new_conversation()
                st.switch_page(assistant)

        recent = c.conversations()
        if recent:
            current = st.session_state.get("conversation_id")
            with st.container(key="recent"):
                for conv in recent:
                    busy = jobs.running(conv["id"]) is not None
                    # A conversation whose answer is being written shows a spinner at its end;
                    # hovering turns it into a stop square, and a click stops the answer.
                    with st.container(key=f"convrow_{conv['id']}{'_busy' if busy else ''}"):
                        if st.button(
                            conv["title"],
                            key=f"conv_{conv['id']}",
                            type="tertiary",
                            width="stretch",
                            # the open conversation is only inert on the Assistant page itself:
                            # from History, Tickets or Platform it is the way back to the chat
                            disabled=on_assistant and conv["id"] == current,
                        ):
                            c.open_conversation(conv["id"])
                            st.switch_page(assistant)
                        if busy:
                            st.button(
                                "Stop",
                                key=f"convstop_{conv['id']}",
                                type="tertiary",
                                help="Answer in progress · click to stop",
                                on_click=jobs.stop,
                                args=(conv["id"],),
                            )

        with st.container(key="side_foot"):
            _health_status()
        with st.container(key="account"):  # pinned to the bottom of the sidebar (CSS)
            _account_popover()


def main() -> None:
    st.set_page_config(
        page_title="GridSight assistant",
        page_icon=str(c.UI_DIR / "static" / "mark.svg"),
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    assistant = st.Page(
        c.UI_DIR / "views" / "assistant.py",
        title="Assistant",
        icon=":material/chat_bubble:",
        default=True,
    )
    pages = [
        assistant,  # keep first: style.css hides the first sidebar row ("+ New chat" replaces it)
        st.Page(c.UI_DIR / "views" / "history.py", title="History", icon=":material/history:"),
        st.Page(
            c.UI_DIR / "views" / "tickets.py",
            title="Tickets",
            icon=":material/confirmation_number:",
        ),
        st.Page(
            c.UI_DIR / "views" / "platform.py", title="Platform", icon=":material/monitor_heart:"
        ),
    ]
    signed_in = c.principal() is not None
    # Declared on the sign-in page too: otherwise the menu stays on screen after "Log out", and
    # an address such as /tickets is lost at sign-in.
    page = st.navigation(pages, position="sidebar" if signed_in else "hidden")
    if not signed_in:
        # After "Log out" the sidebar would stay open and empty beside the sign-in form.
        st.markdown(
            '<style>[data-testid="stSidebar"] { display: none; }</style>', unsafe_allow_html=True
        )
        render_login()
        return

    st.logo(str(c.UI_DIR / "static" / "logo.svg"), icon_image=str(c.UI_DIR / "static" / "mark.svg"))
    jobs.collect()  # answers finished in the background go to their conversations first
    render_sidebar(assistant, on_assistant=page.url_path == assistant.url_path)
    page.run()
    if jobs.jobs():
        _job_watcher()


@st.fragment(run_every=1)
def _job_watcher() -> None:
    """While a question runs in the background (on any page), rerun the app once it ends, so
    that its answer is stored and the sidebar spinner goes away. Watching every job, running or
    just finished, also covers one that ended during this very run (after `collect`)."""
    if any(not job.running for job in jobs.jobs().values()):
        st.rerun(scope="app")


if __name__ == "__main__":
    main()
