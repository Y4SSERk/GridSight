"""Shared pieces of the GridSight web UI: API access, session, health, validation, cards.

The UI is a thin client of the GridSight API: it holds no models, database connections or
secrets. Every value placed inside ``unsafe_allow_html`` markup goes through ``esc`` first.

The API client and the MLflow probe are looked up through their modules on every call (not
imported by name), so tests can patch them at their origin.
"""

from __future__ import annotations

import html
import threading
import time
import uuid
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

import streamlit as st
from PIL import Image, UnidentifiedImageError

from gridsight.experiment import tracking
from gridsight.ui import api_client as client
from gridsight.ui.api_client import ApiError, UiSettings

if TYPE_CHECKING:
    from gridsight.security.auth import Principal
    from gridsight.ui.api_client import ApiClient


def esc(value: str) -> str:
    """Escape a user/API value for unsafe_allow_html markup (every such value MUST go through it).

    Newlines become <br>: a blank line would otherwise end Markdown's raw-HTML block and
    split the surrounding markup.
    """
    return html.escape(str(value)).replace("\r\n", "\n").replace("\n", "<br>")


UI_DIR = Path(__file__).parent
ALLOWED_IMAGE_EXTENSIONS: tuple[str, ...] = ("png", "jpg", "jpeg", "webp")
MAX_IMAGE_SIZE_BYTES = 8 * 1024 * 1024  # the API's limit per image
MAX_IMAGES = 3  # the API's limit per question
APPROVAL_TTL_SECONDS = 300  # validity of a ticket approval, set by the API

# (icon, title in English, prompt in French) for the empty-state suggestion cards.
SAMPLE_QUERIES: tuple[tuple[str, str, str], ...] = (
    (
        ":material/warning:",
        "Diagnose a defect",
        "Comment identifier une microfissure sur une image d'électroluminescence ?",
    ),
    (
        ":material/solar_power:",
        "Explore failure modes",
        "Quelles sont les causes de la dégradation induite par potentiel (PID) ?",
    ),
    (
        ":material/history:",
        "Check intervention history",
        "Montre l'historique des interventions sur cet équipement.",
    ),
    (
        ":material/confirmation_number:",
        "Prepare a ticket",
        "Prépare un ticket pour inspecter un module présentant un point chaud.",
    ),
)
DEFAULT_SAMPLE_QUERY = SAMPLE_QUERIES[0][2]

MATCH_TYPE_LABELS: dict[str, str] = {
    "exact_code": "exact code",
    "fts": "keyword",
    "dense_text": "semantic",
    "visual": "figure",
    "reranked": "merged",
}

HISTORY_FIELD_LABELS: dict[str, str] = {
    "ticket_id": "Reference",
    "event_date": "Date",
    "observation": "Intervention report",
    "status": "Status",
    "equipment_id": "Equipment",
    "citation": "Citation",
    "id": "Ticket",
    "title": "Title",
    "description": "Description",
    "created_at": "Created",
    "created_by": "Created by",
}

SERVICE_LABELS: tuple[tuple[str, str, bool], ...] = (
    ("api", "GridSight API", False),
    ("postgres", "PostgreSQL", False),
    ("qdrant", "Qdrant", False),
    ("minio", "MinIO", False),
    ("mlflow", "MLflow", True),  # started on demand: stopped is the normal state
)


# ------------------------------------------------------------------------------ API & session


@st.cache_resource
def get_ui_settings() -> UiSettings:
    return UiSettings()


def api() -> ApiClient:
    """API client carrying this browser session's token (if logged in)."""
    return client.ApiClient(
        get_ui_settings().gridsight_api_url, token=st.session_state.get("session_token")
    )


def principal() -> Principal | None:
    result: Principal | None = st.session_state.get("principal")
    return result


def end_session() -> None:
    for key in ("principal", "session_token"):
        st.session_state.pop(key, None)


def describe_api_error(exc: ApiError, action: str) -> str:
    if exc.status == 0:
        return f"{action}: the GridSight API is not reachable. {exc.detail}"
    if exc.status == 503:
        return f"{action}: the assistant is busy or degraded, try again in a moment. ({exc.detail})"
    if exc.status == 403:
        return f"{action}: your account is not allowed to do this. ({exc.detail})"
    return f"{action}: {exc.detail}"


def _show_api_error(exc: ApiError, action: str) -> None:
    """Explain a failed API call; an expired session sends the user back to the login page."""
    if exc.status == 401:
        end_session()
        st.session_state["login_notice"] = "Your session has expired. Please sign in again."
        st.rerun()
    card("neutral", "Something went wrong", esc(describe_api_error(exc, action)))


# ------------------------------------------------------------------------------ health & status


def check_services_health(
    api: ApiClient, mlflow_uri: str, probe_mlflow: bool = True
) -> dict[str, bool]:
    """Availability of the API and of the stores behind it, checked independently."""
    status = {"api": False, "postgres": False, "qdrant": False, "minio": False, "mlflow": False}
    try:
        checks = api.health().get("checks", {})
        status["api"] = True
        for name in ("postgres", "qdrant", "minio"):
            status[name] = bool(checks.get(name))
    except ApiError:
        pass
    if probe_mlflow:
        status["mlflow"] = tracking.mlflow_is_running(mlflow_uri)
    return status


# Service health, shared by every session of this UI process: the last result is shown at
# once and refreshed in the background when older than 30 s. A click never waits for the
# probes (the MLflow one takes 2-4 s on Windows when MLflow is stopped).
_HEALTH_TTL_SECONDS = 30.0
_health_lock = threading.Lock()
_health: dict[str, tuple[float, dict[str, bool]]] = {}  # API url -> (checked at, status)
_health_refreshing: set[str] = set()


def _refresh_health(api_client: ApiClient, mlflow_uri: str, key: str) -> None:
    try:
        status = check_services_health(api_client, mlflow_uri)
        with _health_lock:
            _health[key] = (time.monotonic(), status)
    finally:
        with _health_lock:
            _health_refreshing.discard(key)


# `token` is only a cache key: it keeps each user's cached data apart. It must not be
# renamed `_token`, because Streamlit does not hash arguments starting with `_`.
@st.cache_data(ttl=30, show_spinner=False)
def cached_platform_status(_api: ApiClient, token: str | None) -> dict[str, Any]:  # noqa: ARG001
    """Readable documents and vector counts, per session token, refreshed every 30 s."""
    return _api.platform_status()


def platform_status() -> dict[str, Any] | None:
    """The platform status, or None (with an explanation shown) when the API refuses."""
    try:
        return cached_platform_status(api(), st.session_state.get("session_token"))
    except ApiError as exc:
        _show_api_error(exc, "Platform status unavailable")
        return None


def services_health() -> dict[str, bool]:
    """The services' last known health, without waiting (see `_health`)."""
    api_client = api()
    mlflow_uri = get_ui_settings().mlflow_tracking_uri
    key = api_client.base_url
    with _health_lock:
        known = _health.get(key)
        stale = known is None or time.monotonic() - known[0] > _HEALTH_TTL_SECONDS
        refresh = stale and key not in _health_refreshing
        if refresh:
            _health_refreshing.add(key)
    if refresh:
        threading.Thread(
            target=_refresh_health, args=(api_client, mlflow_uri, key), daemon=True
        ).start()
    if known is None:
        # First check of this process: the API's own checks now (fast), MLflow in background.
        status = check_services_health(api_client, mlflow_uri, probe_mlflow=False)
        with _health_lock:
            known = _health.setdefault(key, (0.0, status))
    return known[1]


# ------------------------------------------------------------------------------ equipment


def equipment_choices(user: Principal) -> list[str]:
    return sorted(user.equipment_permissions)


def current_equipment(user: Principal) -> str:
    """The selected equipment, kept outside any widget so it survives page changes."""
    choices = equipment_choices(user)
    current = st.session_state.get("equipment", "")
    if current not in choices:
        current = choices[0] if choices else ""
        st.session_state["equipment"] = current
    return str(current)


def _copy_equipment(widget_key: str) -> None:
    st.session_state["equipment"] = st.session_state[widget_key]


def equipment_picker(user: Principal, key: str) -> str:
    """Equipment chip: a popover holding a radio over the equipment the user may access."""
    current = current_equipment(user)
    choices = equipment_choices(user)
    with st.popover(f":material/dns: {current or 'No equipment'}"):
        st.markdown('<div class="md-ph">equipment you can access</div>', unsafe_allow_html=True)
        if not choices:
            st.caption("Your account has no equipment permission.")
        else:
            widget_key = f"_equipment_{key}"
            st.radio(
                "Equipment",
                choices,
                index=choices.index(current),
                key=widget_key,
                label_visibility="collapsed",
                format_func=lambda eq: f"{eq}  ·  {', '.join(user.equipment_permissions[eq])}",
                on_change=_copy_equipment,
                args=(widget_key,),
            )
    return current_equipment(user)


# ------------------------------------------------------------------------------ conversations


def messages() -> list[dict[str, Any]]:
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    result: list[dict[str, Any]] = st.session_state["messages"]
    return result


def conversations() -> list[dict[str, Any]]:
    if "conversations" not in st.session_state:
        st.session_state["conversations"] = []
    result: list[dict[str, Any]] = st.session_state["conversations"]
    return result


def remember_conversation(title: str) -> None:
    """Register the current thread in the Recent list (once, titled by its first question)."""
    conv_id = st.session_state.setdefault("conversation_id", uuid.uuid4().hex)
    if any(c["id"] == conv_id for c in conversations()):
        return
    conversations().insert(
        0, {"id": conv_id, "title": title.strip()[:60] or "Photo question", "messages": messages()}
    )
    del conversations()[8:]


def new_conversation() -> None:
    st.session_state["messages"] = []
    st.session_state["conversation_id"] = uuid.uuid4().hex
    st.session_state.pop("composer_error", None)


def open_conversation(conv_id: str) -> None:
    for conv in conversations():
        if conv["id"] == conv_id:
            st.session_state["messages"] = conv["messages"]
            st.session_state["conversation_id"] = conv_id
            return


def seconds_left(ticket: dict[str, Any]) -> int:
    return max(0, int(ticket["expires_at"] - time.time()))


def pending_tickets() -> list[tuple[str, dict[str, Any]]]:
    """(conversation id, ticket) for every approval still waiting, across conversations."""
    found: list[tuple[str, dict[str, Any]]] = []
    current = st.session_state.get("conversation_id", "")
    threads = [(c["id"], c["messages"]) for c in conversations()]
    if not any(cid == current for cid, _ in threads):
        threads.insert(0, (current, messages()))
    for cid, thread in threads:
        for msg in thread:
            ticket = msg.get("ticket")
            if ticket and ticket["state"] == "pending" and seconds_left(ticket) > 0:
                found.append((cid, ticket))
    return found


# ------------------------------------------------------------------------------ images


def load_visual_asset_bytes(
    api: ApiClient, document_id: str, element_id: str
) -> tuple[bytes | None, str | None]:
    """A figure through the API (which checks the user may see it). Returns (bytes, error)."""
    try:
        data = api.asset_image(document_id, element_id)
    except ApiError as exc:
        return None, f"Figure unavailable for {element_id}: {exc.detail}"
    if not data:
        return None, f"Figure is empty for {element_id}."
    return data, None


# `token` is only a cache key: it keeps each user's cached data apart. It must not be
# renamed `_token`, because Streamlit does not hash arguments starting with `_`.
@st.cache_data(ttl=300, show_spinner=False, max_entries=64)
def _cached_asset(
    _api: ApiClient,
    token: str | None,  # noqa: ARG001
    document_id: str,
    element_id: str,
) -> bytes:
    """Figure bytes per session token (so per user's access), kept 5 min; errors are not cached."""
    return _api.asset_image(document_id, element_id)


def figure_bytes(document_id: str, element_id: str) -> tuple[bytes | None, str | None]:
    """A figure for the thread, fetched once per session and reused across reruns."""
    try:
        data = _cached_asset(api(), st.session_state.get("session_token"), document_id, element_id)
    except ApiError as exc:
        if exc.status == 401:
            _show_api_error(exc, "Figure unavailable")
        return None, f"Figure unavailable for {element_id}: {exc.detail}"
    if not data:
        return None, f"Figure is empty for {element_id}."
    return data, None


def validate_uploaded_images(
    uploaded_files: list[Any] | None,
) -> tuple[list[tuple[str, bytes]], list[str]]:
    """Validate uploaded image files (extension, size limit, and PIL readability).

    Returns a tuple of (valid_images, error_messages) without persisting any files.
    """
    if not uploaded_files:
        return [], []

    valid_images: list[tuple[str, bytes]] = []
    errors: list[str] = []
    limit_mb = MAX_IMAGE_SIZE_BYTES // (1024 * 1024)

    for uploaded in uploaded_files:
        filename = str(getattr(uploaded, "name", "image"))
        ext = Path(filename).suffix.lower().lstrip(".")
        if ext not in ALLOWED_IMAGE_EXTENSIONS:
            errors.append(
                f"Unsupported file type for '{filename}'. Allowed formats: PNG, JPG, JPEG, WEBP."
            )
            continue

        raw_bytes = bytes(uploaded.getvalue())
        if not raw_bytes:
            errors.append(f"Uploaded file '{filename}' is empty.")
            continue

        if len(raw_bytes) > MAX_IMAGE_SIZE_BYTES:
            size_mb = len(raw_bytes) / (1024 * 1024)
            errors.append(
                f"Image '{filename}' ({size_mb:.1f} MB) exceeds the {limit_mb} MB maximum size limit."
            )
            continue

        try:
            with Image.open(BytesIO(raw_bytes)) as img:
                img.verify()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            errors.append(f"Invalid or corrupted image '{filename}': {exc}")
            continue

        valid_images.append((filename, raw_bytes))

    return valid_images, errors


def format_table_data(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate dictionary keys for tabular display."""
    return [{HISTORY_FIELD_LABELS.get(k, k): v for k, v in r.items()} for r in records]


# ------------------------------------------------------------------------------ markup


def card(tone: str, title: str, body: str = "", foot: str = "") -> None:
    """A bordered card. ``title``, ``body`` and ``foot`` must already be escaped markup.

    tone: "ok" (emerald: verified / created), "warm" (amber: safety / approvals), "neutral".
    """
    parts = [f'<div class="md-card md-{tone}"><div class="md-ch">{title}</div>']
    if body:
        parts.append(f'<div class="md-cb">{body}</div>')
    if foot:
        parts.append(f'<div class="md-cf">{foot}</div>')
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def dot(state: str) -> str:
    """Status dot: "g" (emerald), "w" (amber) or "" (faint)."""
    return f'<span class="md-dot {state}"></span>'


def page_header(title: str, lead_html: str) -> None:
    """Serif page title and lead line (``lead_html`` must already be escaped)."""
    st.markdown(
        f'<h1 class="md-h1">{esc(title)}</h1><p class="md-lead">{lead_html}</p>',
        unsafe_allow_html=True,
    )


def top_bar(crumb: str) -> None:
    """Breadcrumb on the left, active-revision pill on the right."""
    status = platform_status()
    docs = (status or {}).get("documents", [])
    active = [d for d in docs if d.get("revision_id")]
    if len(active) == 1:
        pill = f'<span class="md-ver">{dot("g")}active revision {esc(str(active[0]["active_revision"]))}</span>'
    elif active:
        pill = f'<span class="md-ver">{dot("g")}{len(active)} active revisions</span>'
    else:
        pill = f'<span class="md-ver md-ver-w">{dot("w")}no active revision</span>'
    left = (
        "<b>Assistant</b>"
        if crumb == "Assistant"
        else f"<span>GridSight</span><span>/</span><b>{esc(crumb)}</b>"
    )
    st.markdown(
        f'<div class="md-top"><div class="md-crumb">{left}</div>{pill}</div>',
        unsafe_allow_html=True,
    )


def empty_state(text: str) -> None:
    st.markdown(f'<div class="md-empty">{esc(text)}</div>', unsafe_allow_html=True)
