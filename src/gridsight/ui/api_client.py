"""HTTP client of the GridSight API, used by the web UI.

The UI holds no models, database connections or secrets: everything goes through the API, the
single authenticated boundary. The models are therefore loaded once, in the API process.
"""

from __future__ import annotations

import json
import threading
from typing import TYPE_CHECKING, Any
from urllib.parse import quote
from uuid import UUID

import httpx
from pydantic_settings import BaseSettings, SettingsConfigDict

from gridsight.security.auth import Principal

if TYPE_CHECKING:
    from collections.abc import Iterator


class UiSettings(BaseSettings):
    """What the UI needs: where the API (and, optionally, MLflow) live. No secrets."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gridsight_api_url: str = "http://127.0.0.1:8000"
    mlflow_tracking_uri: str = "http://127.0.0.1:5000"
    # Set only where the UI is reachable through the TLS proxy alone (docker compose): elsewhere
    # a visitor could forge X-Forwarded-For and escape the login lockout.
    gridsight_ui_behind_proxy: bool = False


class ApiError(Exception):
    """An API call failed: HTTP status (0 when the API is unreachable) and its detail."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"{status}: {detail}" if status else detail)
        self.status = status
        self.detail = detail


# A streamed answer can take minutes on CPU: only the connection and each read are bounded.
_STREAM_TIMEOUT = httpx.Timeout(connect=5.0, read=300.0, write=30.0, pool=5.0)

# One HTTP client for the whole UI process. Building an httpx client loads the TLS trust store
# (about 0.6-0.8 s on Windows), and `httpx.request()` builds a new one per call: every click
# used to wait that long per API call. A shared client also reuses its connections. It is
# thread-safe, so the background answer threads share it too. Each call passes its own timeout.
_CLIENT: httpx.Client | None = None
_CLIENT_LOCK = threading.Lock()


def _http() -> httpx.Client:
    global _CLIENT
    if _CLIENT is None:
        with _CLIENT_LOCK:
            if _CLIENT is None:
                _CLIENT = httpx.Client(
                    limits=httpx.Limits(max_connections=32, max_keepalive_connections=8)
                )
    return _CLIENT


class ApiClient:
    def __init__(self, base_url: str, token: str | None = None, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    # ------------------------------------------------------------------ plumbing

    def _headers(self, client_ip: str | None = None) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        if client_ip:
            headers["X-Forwarded-For"] = client_ip
        return headers

    @staticmethod
    def _detail(resp: httpx.Response) -> str:
        try:
            detail = resp.json().get("detail", resp.text)
        except ValueError, AttributeError:
            detail = resp.text
        return str(detail)

    def _request(
        self,
        method: str,
        path: str,
        timeout: httpx.Timeout | None = None,
        client_ip: str | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        try:
            resp = _http().request(
                method,
                f"{self.base_url}{path}",
                headers=self._headers(client_ip),
                timeout=timeout or self.timeout,
                **kwargs,
            )
        except httpx.HTTPError as exc:
            raise ApiError(0, f"API unreachable at {self.base_url} ({exc})") from exc
        if resp.status_code >= 400:
            raise ApiError(resp.status_code, self._detail(resp))
        return resp

    # ------------------------------------------------------------------ session

    def login(self, username: str, password: str, client_ip: str | None = None) -> str:
        """Open a session; returns its token (also kept by this client).

        `client_ip` is the visitor's address: without it every visitor of the UI shares the
        UI's own, and one person's failed attempts would lock the account for all of them.
        """
        body = self._request(
            "POST",
            "/auth/login",
            client_ip=client_ip,
            json={"username": username, "password": password},
        ).json()
        self.token = str(body["token"])
        return self.token

    def logout(self) -> None:
        if self.token:
            self._request("POST", "/auth/logout")
            self.token = None

    def telegram_link_code(self) -> dict[str, Any]:
        """A one-time code linking the caller's Telegram account (404 if Telegram is off)."""
        body: dict[str, Any] = self._request("POST", "/telegram/link-code").json()
        return body

    def me(self) -> Principal:
        body = self._request("GET", "/me").json()
        return Principal(
            user_id=UUID(body["user_id"]),
            username=body["username"],
            role=body["role"],
            access_groups=list(body["access_groups"]),
            equipment_permissions={k: list(v) for k, v in body["equipment_permissions"].items()},
        )

    # ------------------------------------------------------------------ status

    def health(self) -> dict[str, Any]:
        """Dependency checks; a degraded API (HTTP 503) still returns its checks."""
        try:
            resp = _http().get(f"{self.base_url}/health", headers=self._headers(), timeout=5.0)
        except httpx.HTTPError as exc:
            raise ApiError(0, f"API unreachable at {self.base_url} ({exc})") from exc
        result: dict[str, Any] = resp.json()
        return result

    def platform_status(self) -> dict[str, Any]:
        result: dict[str, Any] = self._request("GET", "/platform/status").json()
        return result

    # ------------------------------------------------------------------ assistant

    def ask_stream(
        self,
        question: str,
        equipment_id: str = "",
        images: list[tuple[str, bytes]] | None = None,
        query_id: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream the answer: {"type": "stage" | "draft" | "token" | "final" | "cancelled" |
        "error", ...} events. With a `query_id`, `cancel_query(query_id)` stops the run."""
        files = [("images", (name, data, _image_type(name))) for name, data in images or []]
        data = {"question": question, "equipment_id": equipment_id}
        if query_id:
            data["query_id"] = query_id
        try:
            with _http().stream(
                "POST",
                f"{self.base_url}/query/stream",
                headers=self._headers(),
                data=data,
                files=files or None,
                timeout=_STREAM_TIMEOUT,
            ) as resp:
                if resp.status_code >= 400:
                    resp.read()
                    raise ApiError(resp.status_code, self._detail(resp))
                for line in resp.iter_lines():
                    if line.strip():
                        yield json.loads(line)
        except httpx.HTTPError as exc:
            raise ApiError(0, f"API unreachable at {self.base_url} ({exc})") from exc

    def transcribe(self, audio: bytes, content_type: str = "audio/wav") -> str:
        """The text of a spoken question, for the user to check before sending it."""
        ext = content_type.split("/")[-1].split(";")[0] or "wav"
        files = {"audio": (f"question.{ext}", audio, content_type)}
        resp = self._request("POST", "/transcribe", files=files, timeout=_STREAM_TIMEOUT)
        return str(resp.json()["text"])

    def cancel_query(self, query_id: str) -> None:
        """Stop one of this user's running queries; its stream then ends with "cancelled"."""
        self._request("POST", f"/query/{quote(query_id, safe='')}/cancel")

    def asset_image(self, document_id: str, element_id: str) -> bytes:
        return self._request("GET", f"/assets/{document_id}/{element_id}/image").content

    def document_pdf(self, document_id: str) -> bytes:
        """Source PDF of the document's active revision (the API checks the user may read it)."""
        return self._request("GET", f"/documents/{quote(document_id, safe='')}/pdf").content

    # ------------------------------------------------------------------ equipment & tickets

    def history(self, equipment_id: str) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = self._request(
            "GET", f"/equipment/{equipment_id}/history"
        ).json()
        return result

    def open_tickets(self, equipment_id: str) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = self._request(
            "GET", f"/equipment/{equipment_id}/tickets"
        ).json()
        return result

    def propose_ticket(self, equipment_id: str, title: str, description: str) -> dict[str, Any]:
        """Step 1: a single-use approval bound to this exact content."""
        result: dict[str, Any] = self._request(
            "POST",
            "/tickets/proposals",
            json={"equipment_id": equipment_id, "title": title, "description": description},
        ).json()
        return result

    def create_ticket(
        self,
        equipment_id: str,
        title: str,
        description: str,
        approval_id: str,
        approval_token: str,
    ) -> dict[str, Any]:
        """Step 2: the explicit confirmation, consuming the approval."""
        result: dict[str, Any] = self._request(
            "POST",
            "/tickets",
            json={
                "equipment_id": equipment_id,
                "title": title,
                "description": description,
                "approval_id": approval_id,
                "approval_token": approval_token,
            },
        ).json()
        return result


def _image_type(name: str) -> str:
    lower = name.lower()
    if lower.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if lower.endswith(".webp"):
        return "image/webp"
    return "image/png"
