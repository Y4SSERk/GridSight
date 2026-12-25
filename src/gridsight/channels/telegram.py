"""Telegram channel: technicians ask GridSight from a Telegram bot.

Flow: the API process polls Telegram's Bot API (``getUpdates``, long polling) in a background
thread, so nothing is exposed to the internet: no webhook, no public URL, no tunnel. Each
private message goes to `TelegramBot`, which replies with ``sendMessage`` once the assistant
has answered.

Identity: a Telegram account is not a GridSight credential by itself. A logged-in user asks
``POST /telegram/link-code`` for a one-time code (10 minutes, single use) and sends
``/link <code>`` to the bot (or opens the code's ``t.me`` link, which sends ``/start <code>``);
the Telegram account is then bound to theirs. Only an HMAC of the Telegram user id is stored.
Every question then runs with that account's role and equipment permissions, resolved
server-side at each message (a deactivated account stops answering at once).

Commands (with or without the leading slash): ``help``, ``link <code>``, ``unlink``,
``equipment <ID>`` / ``equipment none``, ``approve`` / ``cancel`` (a ticket proposal). Anything
else, photos (with an optional caption) and voice messages are questions for the assistant. A
voice message is transcribed locally and its transcript is shown above the answer; it is always
a question, never a command, so a spoken "approve" cannot create a ticket. Group chats are
ignored: answers can carry restricted maintenance data.

Tickets keep their human-in-the-loop: the assistant only proposes one, and the ticket is
created only when the same user replies ``approve`` within the approval's 5 minutes. The
approval token stays in this process's memory, never in a message.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import secrets
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Protocol
from uuid import UUID, uuid5

from sqlalchemy import text

from gridsight import speech
from gridsight.api.limits import QueryRateLimiter
from gridsight.application import ask
from gridsight.inference import ModelBusyError
from gridsight.orchestration.graph import evidence_to_show
from gridsight.retrieval.citation import CANONICAL_CITATION_PATTERN
from gridsight.security.auth import AuthError, audit

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine

    from gridsight.application import Services
    from gridsight.config import Settings
    from gridsight.orchestration.graph import AssistantState
    from gridsight.security.auth import Principal

logger = logging.getLogger(__name__)

TELEGRAM_API = "https://api.telegram.org"
LINK_CODE_TTL = timedelta(minutes=10)
# Unambiguous characters (no 0/O, 1/I/L): 31^8, about 40 bits, against 5 tries per 15 minutes.
_CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"
_CODE_LENGTH = 8
MAX_REPLY_CHARS = 4000  # Telegram's limit is 4096 characters per message
MAX_MEDIA_BYTES = 8 * 1024 * 1024
APPROVAL_TTL_SECONDS = 300
_POLL_SECONDS = 30  # long-polling wait inside Telegram
_HTTP_TIMEOUT = 20
_RETRY_SECONDS = (1, 2, 5, 15, 30, 60)  # back-off while Telegram cannot be reached

_COMMAND = r"^\s*/?{}(?:@\w+)?"
_LINK = re.compile(_COMMAND.format(r"(?:link|start)") + r"\s+([A-Za-z0-9]{4,16})\s*$", re.I)
_EQUIPMENT = re.compile(_COMMAND.format("equipment") + r"\s+([A-Za-z0-9._-]{1,100})\s*$", re.I)
_WORD = re.compile(_COMMAND.format(r"(help|start|unlink|approve|cancel)") + r"\s*[.!]?\s*$", re.I)
_NAMESPACE = UUID("7d0c0a40-3f43-4c69-8d0e-6c8f3c2c7a11")  # rate-limit keys for unlinked senders

HELP_TEXT = (
    "GridSight answers PV maintenance questions from the documentation, with page citations.\n\n"
    "- Ask a question by text or voice message, or send an inspection photo (with a caption "
    "if you like).\n"
    "- /equipment INV-01: ask about one equipment (maintenance history, tickets). "
    "/equipment none: stop.\n"
    "- /approve or /cancel: confirm or drop a ticket proposal.\n"
    "- /unlink: disconnect this Telegram account from GridSight."
)
NOT_LINKED_TEXT = (
    "This Telegram account is not linked to GridSight. Sign in to GridSight, choose "
    "Link Telegram in the account menu, then send: /link <code>"
)
BUSY_TEXT = "The assistant is busy. Please send your question again in a minute."


# ----------------------------------------------------------------------------- updates


@dataclass(frozen=True)
class IncomingMessage:
    chat_id: int  # where the reply goes
    sender: str  # the Telegram user id, digits
    text: str = ""
    photo_id: str = ""  # file_id of the largest size of a photo
    kind: str = "text"  # text | photo | voice | other
    voice_id: str = ""  # file_id of a voice message
    duration: int = 0  # of a voice message, in seconds (as Telegram reports it)


def parse_update(update: dict[str, Any]) -> IncomingMessage | None:
    """The private user message of an update; None for anything else (groups, edits, bots)."""
    message = update.get("message")
    if not isinstance(message, dict):
        return None
    chat, sender = message.get("chat") or {}, message.get("from") or {}
    chat_id, user_id = chat.get("id"), sender.get("id")
    if chat.get("type") != "private" or sender.get("is_bot") or not isinstance(chat_id, int):
        return None
    if not isinstance(user_id, int):
        return None
    if isinstance(message.get("text"), str):
        return IncomingMessage(chat_id, str(user_id), message["text"])
    photos = message.get("photo")
    if isinstance(photos, list) and photos and isinstance(photos[-1], dict):
        caption = message.get("caption")
        return IncomingMessage(
            chat_id,
            str(user_id),
            caption if isinstance(caption, str) else "",
            str(photos[-1].get("file_id", "")),
            kind="photo",
        )
    voice = message.get("voice")
    if isinstance(voice, dict) and voice.get("file_id"):
        duration = voice.get("duration")
        return IncomingMessage(
            chat_id,
            str(user_id),
            kind="voice",
            voice_id=str(voice["file_id"]),
            duration=duration if isinstance(duration, int) else 0,
        )
    return IncomingMessage(chat_id, str(user_id), kind="other")


# ----------------------------------------------------------------------------- Bot API


class Messenger(Protocol):
    def bot_username(self) -> str: ...

    def get_updates(self, offset: int) -> list[dict[str, Any]]: ...

    def send_text(self, chat_id: int, body: str) -> None: ...

    def download_photo(self, file_id: str) -> bytes: ...

    def download_voice(self, file_id: str) -> bytes: ...


class TelegramClient:
    """Calls Telegram's Bot API. The token is part of every URL: no URL is ever logged."""

    def __init__(self, settings: Settings) -> None:
        self._token = settings.telegram_bot_token

    def __repr__(self) -> str:  # never show the token
        return f"TelegramClient(bot_id={self._token.split(':', 1)[0]!r})"

    def _call(self, method: str, params: dict[str, Any], timeout: float = _HTTP_TIMEOUT) -> Any:
        request = urllib.request.Request(  # noqa: S310 - fixed https URL
            f"{TELEGRAM_API}/bot{self._token}/{method}",
            data=json.dumps(params).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:  # noqa: S310  # nosec B310
                body = json.loads(resp.read(1024 * 1024))
        except urllib.error.HTTPError as exc:
            # Telegram names the problem (bad token, user blocked the bot, ...).
            detail = exc.read(300).decode("utf-8", "replace")
            raise RuntimeError(f"Telegram {method} failed: HTTP {exc.code} {detail}") from None
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Telegram {method} failed: {exc.reason}") from None
        if not body.get("ok"):
            raise RuntimeError(f"Telegram {method} failed: {body.get('description')}")
        return body["result"]

    def get_updates(self, offset: int) -> list[dict[str, Any]]:
        params = {"offset": offset, "timeout": _POLL_SECONDS, "allowed_updates": ["message"]}
        result: list[dict[str, Any]] = self._call(
            "getUpdates", params, timeout=_POLL_SECONDS + _HTTP_TIMEOUT
        )
        return result

    def bot_username(self) -> str:
        return str(self._call("getMe", {}).get("username", ""))

    def send_text(self, chat_id: int, body: str) -> None:
        self._call("sendMessage", {"chat_id": chat_id, "text": body[:MAX_REPLY_CHARS]})

    def download_photo(self, file_id: str) -> bytes:
        data = self._download(file_id, "Photo")
        if not data.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")) and data[8:12] != b"WEBP":
            raise ValueError("Unsupported image type")
        return data

    def download_voice(self, file_id: str) -> bytes:
        data = self._download(file_id, "Voice message")
        if not data.startswith(b"OggS"):  # Telegram voice messages are Ogg Opus
            raise ValueError("Unsupported voice message format")
        return data

    def _download(self, file_id: str, what: str) -> bytes:
        info = self._call("getFile", {"file_id": file_id})
        path = str(info.get("file_path", ""))
        if not path or ".." in path or int(info.get("file_size") or 0) > MAX_MEDIA_BYTES:
            raise ValueError(f"{what} unavailable or too large")
        url = f"{TELEGRAM_API}/file/bot{self._token}/{path}"
        try:
            with urllib.request.urlopen(url, timeout=_HTTP_TIMEOUT) as resp:  # noqa: S310  # nosec B310
                data: bytes = resp.read(MAX_MEDIA_BYTES + 1)
        except urllib.error.URLError as exc:
            raise RuntimeError(f"{what} download failed: {getattr(exc, 'code', exc)}") from None
        if len(data) > MAX_MEDIA_BYTES:
            raise ValueError(f"{what} too large")
        return data


# ----------------------------------------------------------------------------- storage


class TelegramStore:
    """Linked Telegram accounts and link codes (PostgreSQL, digests only)."""

    def __init__(self, engine: Engine, secret: str) -> None:
        self.engine = engine
        self._key = secret.encode()

    def digest(self, purpose: str, value: str) -> str:
        message = f"gridsight-telegram:{purpose}:{value}".encode()
        return hmac.new(self._key, message, hashlib.sha256).hexdigest()

    def create_link_code(self, user_id: UUID) -> str:
        """A new one-time code for this user (any earlier unused code stops working)."""
        code = "".join(secrets.choice(_CODE_ALPHABET) for _ in range(_CODE_LENGTH))
        with self.engine.begin() as conn:
            conn.execute(text("DELETE FROM telegram_link_codes WHERE user_id = :u"), {"u": user_id})
            conn.execute(
                text(
                    "INSERT INTO telegram_link_codes (code_digest, user_id, expires_at) "
                    "VALUES (:c, :u, :exp)"
                ),
                {
                    "c": self.digest("code", code),
                    "u": user_id,
                    "exp": datetime.now(UTC) + LINK_CODE_TTL,
                },
            )
            audit(conn, user_id, "TELEGRAM_LINK_CODE", "telegram")
        return code

    def link(self, code: str, sender: str) -> UUID | None:
        """Consume a valid code and bind the sender to its user; None if the code is not valid."""
        sender_digest = self.digest("sender", sender)
        with self.engine.begin() as conn:
            row = conn.execute(
                text(
                    "DELETE FROM telegram_link_codes WHERE code_digest = :c AND expires_at > NOW() "
                    "RETURNING user_id"
                ),
                {"c": self.digest("code", code.strip().upper())},
            ).first()
            if row is None:
                audit(conn, None, "TELEGRAM_LINK_FAILED", "telegram", sender_digest[:16])
                return None
            user_id = UUID(str(row[0]))
            conn.execute(
                text(
                    """
                    INSERT INTO telegram_links (sender_digest, user_id) VALUES (:s, :u)
                    ON CONFLICT (sender_digest)
                    DO UPDATE SET user_id = EXCLUDED.user_id, equipment_id = '', created_at = NOW()
                    """
                ),
                {"s": sender_digest, "u": user_id},
            )
            audit(conn, user_id, "TELEGRAM_LINKED", "telegram", sender_digest[:16])
        return user_id

    def lookup(self, sender: str) -> tuple[UUID, str] | None:
        """(user id, current equipment) of a linked sender."""
        with self.engine.connect() as conn:
            row = conn.execute(
                text("SELECT user_id, equipment_id FROM telegram_links WHERE sender_digest = :s"),
                {"s": self.digest("sender", sender)},
            ).first()
        return (UUID(str(row[0])), str(row[1])) if row else None

    def unlink(self, sender: str, user_id: UUID) -> None:
        sender_digest = self.digest("sender", sender)
        with self.engine.begin() as conn:
            conn.execute(
                text("DELETE FROM telegram_links WHERE sender_digest = :s"), {"s": sender_digest}
            )
            audit(conn, user_id, "TELEGRAM_UNLINKED", "telegram", sender_digest[:16])

    def set_equipment(self, sender: str, equipment_id: str) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                text("UPDATE telegram_links SET equipment_id = :e WHERE sender_digest = :s"),
                {"e": equipment_id, "s": self.digest("sender", sender)},
            )


# ----------------------------------------------------------------------------- the bot


@dataclass
class _PendingTicket:
    approval: dict[str, Any]
    expires: float


_TABLE_ROW = re.compile(r"^\s*\|(.+)\|\s*$")
_TABLE_RULE = re.compile(r"^\s*\|[\s:|-]+\|\s*$")


def plain_text(markdown: str) -> str:
    """The model's Markdown as plain text: Telegram shows `**`, `#` and `|` literally.

    A table does not fit a phone: each row becomes a list item, its cells named by the header.
    """
    out: list[str] = []
    header: list[str] = []
    lines = re.sub(r"<br\s*/?>", " ", markdown).split("\n")
    for index, line in enumerate(lines):
        row = _TABLE_ROW.match(line)
        if row is None:
            header = []
            line = re.sub(r"^\s{0,3}#{1,6}\s+", "", line)
            out.append(re.sub(r"^(\s*)\*\s+", r"\1- ", line))
            continue
        if _TABLE_RULE.match(line):
            continue
        cells = [cell.strip() for cell in row.group(1).split("|")]
        if index + 1 < len(lines) and _TABLE_RULE.match(lines[index + 1]):
            header = cells
            continue
        names = [f"{name}: " if name else "" for name in header[1:]]
        names += [""] * (len(cells) - 1 - len(names))
        out.append(f"- {cells[0]}")
        out += [f"  {name}{cell}" for name, cell in zip(names, cells[1:], strict=False) if cell]
    text = re.sub(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1", r"\2", "\n".join(out))
    text = re.sub(r"(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])", r"\1", text)
    return re.sub(r"\n{3,}", "\n\n", text.replace("`", "")).strip()


def _numbered_sources(answer: str) -> tuple[str, list[str]]:
    """The answer with each canonical citation as `[n]`, and the page each number stands for."""
    numbers: dict[tuple[str, int], int] = {}

    def number(match: re.Match[str]) -> str:
        page = (match["doc_id"], int(match["page"]))
        return f"[{numbers.setdefault(page, len(numbers) + 1)}]"

    answer = CANONICAL_CITATION_PATTERN.sub(number, answer)
    answer = re.sub(r"(\[\d+\])(?:\s*\1)+", r"\1", answer)  # two passages of one page
    answer = re.sub(r"(?<=[\w.,;:)%*])(?=\[\d+\])", " ", answer)
    return answer, [f"[{n}] {doc}, p. {page}" for (doc, page), n in numbers.items()]


def format_answer(state: AssistantState) -> str:
    """The reply text: the answer, then the pages it rests on."""
    answer, sources = _numbered_sources(str(state.get("final_response") or "").strip())
    answer = plain_text(answer)
    if not sources:
        # No citation to number: list the pages that were read.
        pages: dict[str, set[int]] = {}
        for e in evidence_to_show(state):
            pages.setdefault(e.document_id, set()).add(e.page_number)
        sources = [f"- {doc}, p. {', '.join(map(str, sorted(p)))}" for doc, p in pages.items()]
    tail = ""
    if sources and not state.get("is_blocked") and not state.get("pending_approval"):
        tail += "\n\nSources:\n" + "\n".join(sources)
    report = state.get("citation_report")
    if report is not None and report.has_citations and not report.is_valid:
        tail += "\n\n(Some citations could not be verified: check them in GridSight.)"
    if state.get("pending_approval"):
        tail += "\n\nReply /approve to create this ticket, or /cancel."
    room = MAX_REPLY_CHARS - len(tail)
    if len(answer) > room:  # shorten the text, never the sources
        answer = answer[: room - 40].rstrip() + "\n\n[Answer shortened: see GridSight]"
    return answer + tail


class TelegramBot:
    """Handles one incoming message end to end: identity, command or question, reply."""

    def __init__(
        self,
        svc: Services,
        messenger: Messenger,
        store: TelegramStore,
        query_limiter: QueryRateLimiter,
    ) -> None:
        self.svc = svc
        self.messenger = messenger
        self.store = store
        self.query_limiter = query_limiter
        self.username = ""  # the bot's @username, for t.me links (set once polling starts)
        self._link_limiter = QueryRateLimiter(5, window_seconds=15 * 60)
        self._slots = threading.BoundedSemaphore(svc.settings.telegram_max_concurrent)
        self._pending: dict[UUID, _PendingTicket] = {}
        self._lock = threading.Lock()

    def poll(self, stop: threading.Event) -> None:
        """Receive messages until `stop` is set; each is handled on a small worker pool."""
        offset, failures = 0, 0
        workers = ThreadPoolExecutor(
            self.svc.settings.telegram_max_concurrent + 2, thread_name_prefix="telegram"
        )
        try:
            while not stop.is_set():
                try:
                    if not self.username:
                        self.username = self.messenger.bot_username()
                    updates = self.messenger.get_updates(offset)
                except (
                    RuntimeError,
                    ValueError,
                    OSError,
                ) as exc:  # Telegram unreachable or refusing
                    delay = _RETRY_SECONDS[min(failures, len(_RETRY_SECONDS) - 1)]
                    failures += 1
                    logger.warning("Telegram polling failed (retry in %ss): %s", delay, exc)
                    stop.wait(delay)
                    continue
                failures = 0
                for update in updates:
                    # The next getUpdates call with this offset confirms the update to Telegram.
                    offset = max(offset, int(update.get("update_id", 0)) + 1)
                    message = parse_update(update)
                    if message is not None:
                        workers.submit(self.handle, message)
        finally:
            workers.shutdown(wait=False, cancel_futures=True)

    def handle(self, msg: IncomingMessage) -> None:
        """Process one message; never raises (a worker must not die on one message)."""
        try:
            reply = self._reply(msg)
        except Exception:
            logger.exception("Telegram message handling failed")
            reply = "Sorry, something went wrong. Please try again."
        try:
            self.messenger.send_text(msg.chat_id, reply)
        except Exception:
            logger.exception("Telegram reply could not be sent")

    def _reply(self, msg: IncomingMessage) -> str:
        link = _LINK.match(msg.text) if msg.kind == "text" else None
        if link:
            return self._link(msg.sender, link.group(1))
        linked = self.store.lookup(msg.sender)
        if linked is None:
            return NOT_LINKED_TEXT
        user_id, equipment_id = linked
        try:
            user = self.svc.auth.principal_for_user(user_id)
        except AuthError:
            return "Your GridSight account is inactive. Ask an administrator."
        if msg.kind == "other":
            return (
                "Only text, photos and voice messages are supported. Send /help for the commands."
            )
        word = _WORD.match(msg.text) if msg.kind == "text" else None
        if word:
            return self._command(word.group(1).lower(), msg.sender, user)
        equipment = _EQUIPMENT.match(msg.text) if msg.kind == "text" else None
        if equipment:
            return self._set_equipment(msg.sender, user, equipment.group(1))
        return self._question(msg, user, equipment_id)

    def _link(self, sender: str, code: str) -> str:
        if self._link_limiter.retry_after(uuid5(_NAMESPACE, self.store.digest("sender", sender))):
            return "Too many link attempts. Wait 15 minutes, then try again."
        if self.store.link(code, sender) is None:
            return "This code is not valid or has expired. Generate a new one in GridSight."
        return "Linked. You can now ask questions here. Send /help for the commands."

    def _command(self, word: str, sender: str, user: Principal) -> str:
        if word in ("help", "start"):
            return HELP_TEXT
        if word == "unlink":
            self.store.unlink(sender, user.user_id)
            with self._lock:
                self._pending.pop(user.user_id, None)
            return "This Telegram account is no longer linked to GridSight."
        with self._lock:
            pending = self._pending.pop(user.user_id, None)
        if pending is None or pending.expires < time.monotonic():
            return "There is no ticket proposal waiting for you."
        if word == "cancel":
            return "Ticket proposal dropped. Nothing was created."
        return self._create_ticket(user, pending.approval)

    def _create_ticket(self, user: Principal, approval: dict[str, Any]) -> str:
        eq_id = str(approval["equipment_id"])
        if not user.can(eq_id, "ticket_create"):
            return f"You are not allowed to create a ticket on {eq_id}."
        result = self.svc.mcp.create_ticket(
            equipment_id=eq_id,
            title=str(approval["title"]),
            description=str(approval["description"]),
            approval_token=str(approval["token"]),
            approval_id=str(approval["approval_id"]),
            user_id=user.user_id,
        )
        status = result.get("status_code")
        if status == "rejected":
            return f"The ticket was not created: {result.get('error', 'approval rejected')}"
        if status == "already_exists":
            return "An identical ticket is already open: nothing new was created."
        ticket = result.get("id", "")
        return f"Ticket created on {eq_id}{f' ({ticket})' if ticket else ''}."

    def _set_equipment(self, sender: str, user: Principal, raw: str) -> str:
        eq_id = raw.strip().upper()
        if eq_id == "NONE":
            self.store.set_equipment(sender, "")
            return "Questions are no longer tied to an equipment."
        if not user.can(eq_id, "read"):
            return f"You have no access to equipment {eq_id}."
        self.store.set_equipment(sender, eq_id)
        return f"Questions now concern {eq_id}."

    def _download_media(self, msg: IncomingMessage) -> tuple[list[bytes], bytes] | str:
        """The message's photo or voice recording, or the reply explaining why there is none."""
        try:
            if msg.kind == "photo":
                return [self.messenger.download_photo(msg.photo_id)], b""
            if msg.kind == "voice":
                limit = self.svc.settings.speech_max_seconds
                if msg.duration > limit:
                    return f"Voice messages are limited to {limit} seconds."
                return [], self.messenger.download_voice(msg.voice_id)
        except (ValueError, RuntimeError, OSError) as exc:
            logger.warning("Telegram %s not downloaded: %s", msg.kind, exc)
            if msg.kind == "photo":
                return "The photo could not be read (JPEG, PNG or WebP up to 8 MB)."
            return "The voice message could not be downloaded."
        return HELP_TEXT if not msg.text.strip() else ([], b"")

    def _question(self, msg: IncomingMessage, user: Principal, equipment_id: str) -> str:
        wait = self.query_limiter.retry_after(user.user_id)
        if wait:
            return f"Too many questions. Wait {wait} seconds before asking again."
        media = self._download_media(msg)
        if isinstance(media, str):
            return media
        images, audio = media
        if not self._slots.acquire(blocking=False):
            return BUSY_TEXT
        try:
            question = msg.text
            if audio:
                try:
                    question = speech.transcribe_before(self.svc.settings, audio).text
                except speech.AudioRejectedError as exc:
                    return f"I could not understand the voice message: {exc}."
                except ModelBusyError:
                    return BUSY_TEXT
            if equipment_id and not user.can(equipment_id, "read"):
                equipment_id = ""  # access was revoked since it was chosen
            state = ask(self.svc, user, question[:2000], equipment_id, images)
        finally:
            self._slots.release()
        if state.get("overloaded"):
            return BUSY_TEXT
        if state.get("misconfigured"):
            return "The assistant is misconfigured. Tell your administrator."
        pending = state.get("pending_approval")
        if pending:
            with self._lock:
                self._pending[user.user_id] = _PendingTicket(
                    dict(pending), time.monotonic() + APPROVAL_TTL_SECONDS
                )
        answer = format_answer(state)
        # The transcript first: a misheard question explains an off-target answer.
        return f'Heard: "{question}"\n\n{answer}' if audio else answer
