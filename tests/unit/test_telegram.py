"""Telegram channel: update parsing, Bot API client, polling, and the bot's commands."""

from __future__ import annotations

import io
import json
import threading
import urllib.error
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import UUID, uuid4

import pytest

from gridsight.api.limits import QueryRateLimiter
from gridsight.channels.telegram import (
    BUSY_TEXT,
    HELP_TEXT,
    MAX_REPLY_CHARS,
    NOT_LINKED_TEXT,
    TELEGRAM_API,
    IncomingMessage,
    TelegramBot,
    TelegramClient,
    format_answer,
    parse_update,
)
from gridsight.config import Settings
from gridsight.security.auth import AuthError, Principal

pytestmark = pytest.mark.unit

TOKEN = "123456789:" + "A" * 35
SENDER = "424242"
CHAT = 424242
USER = Principal(
    user_id=UUID("a0000000-0000-0000-0000-000000000001"),
    username="tech-01",
    role="technician",
    access_groups=["default", "technicians"],
    equipment_permissions={"INV-01": ["read", "ticket_create"], "INV-02": ["read"]},
)
JPEG = b"\xff\xd8\xff\xe0" + b"0" * 100


def _settings(**overrides: Any) -> Settings:
    return Settings(**{"telegram_bot_token": TOKEN, **overrides})


def _update(update_id: int = 1, chat_type: str = "private", **message: Any) -> dict[str, Any]:
    body = {
        "message_id": 7,
        "chat": {"id": CHAT, "type": chat_type},
        "from": {"id": int(SENDER), "is_bot": False},
        **message,
    }
    return {"update_id": update_id, "message": body}


# ----------------------------------------------------------------------------- settings


def test_token_is_optional_but_must_look_like_a_bot_token() -> None:
    assert not Settings().telegram_enabled
    assert _settings().telegram_enabled
    with pytest.raises(ValueError, match="TELEGRAM_BOT_TOKEN"):
        _settings(telegram_bot_token="not-a-token")
    assert TOKEN not in repr(_settings())


# ----------------------------------------------------------------------------- updates


def test_parse_keeps_private_user_messages_only() -> None:
    assert parse_update(_update(text="What causes PID?")) == IncomingMessage(
        CHAT, SENDER, "What causes PID?"
    )
    photo = _update(
        caption="EL", photo=[{"file_id": "small"}, {"file_id": "large", "file_size": 9000}]
    )
    assert parse_update(photo) == IncomingMessage(CHAT, SENDER, "EL", "large", kind="photo")
    voice = _update(voice={"file_id": "v", "duration": 4})
    assert parse_update(voice) == IncomingMessage(
        CHAT, SENDER, kind="voice", voice_id="v", duration=4
    )
    assert parse_update(_update(sticker={"file_id": "s"})) == IncomingMessage(
        CHAT, SENDER, kind="other"
    )
    assert parse_update(_update(chat_type="group", text="hi")) is None
    bot = _update(text="hi")
    bot["message"]["from"]["is_bot"] = True
    assert parse_update(bot) is None
    assert parse_update({"update_id": 2, "edited_message": {"text": "x"}}) is None


# ----------------------------------------------------------------------------- Bot API


class _Response(io.BytesIO):
    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _ok(result: Any) -> _Response:
    return _Response(json.dumps({"ok": True, "result": result}).encode())


def test_client_sends_plain_text_capped_to_telegram_limit() -> None:
    client = TelegramClient(_settings())
    assert TOKEN.split(":")[1] not in repr(client)
    with patch("urllib.request.urlopen", return_value=_ok({})) as opened:
        client.send_text(CHAT, "y" * 5000)
    request = opened.call_args.args[0]
    assert request.full_url == f"{TELEGRAM_API}/bot{TOKEN}/sendMessage"
    sent = json.loads(request.data)
    assert sent["chat_id"] == CHAT
    assert len(sent["text"]) == MAX_REPLY_CHARS
    assert "parse_mode" not in sent  # answers are plain text: nothing to escape or inject


def test_client_errors_never_carry_the_token() -> None:
    client = TelegramClient(_settings())
    url = f"{TELEGRAM_API}/bot{TOKEN}/getUpdates"
    error = urllib.error.HTTPError(url, 401, "Unauthorized", {}, io.BytesIO(b"Unauthorized"))  # type: ignore[arg-type]
    with patch("urllib.request.urlopen", side_effect=error), pytest.raises(RuntimeError) as exc:
        client.get_updates(0)
    assert "401" in str(exc.value)
    assert TOKEN not in str(exc.value)
    assert exc.value.__cause__ is None and exc.value.__suppress_context__


def test_photo_is_checked_for_size_and_type() -> None:
    client = TelegramClient(_settings())
    info = {"file_path": "photos/file_1.jpg", "file_size": 100}
    with patch("urllib.request.urlopen", side_effect=[_ok(info), _Response(JPEG)]) as opened:
        assert client.download_photo("large") == JPEG
    assert opened.call_args_list[1].args[0] == f"{TELEGRAM_API}/file/bot{TOKEN}/photos/file_1.jpg"
    too_big = {"file_path": "photos/x.jpg", "file_size": 9 * 1024 * 1024}
    with patch("urllib.request.urlopen", return_value=_ok(too_big)), pytest.raises(ValueError):
        client.download_photo("large")
    with (
        patch("urllib.request.urlopen", side_effect=[_ok(info), _Response(b"%PDF-1.7")]),
        pytest.raises(ValueError, match="Unsupported"),
    ):
        client.download_photo("large")


def test_voice_download_accepts_ogg_only() -> None:
    client = TelegramClient(_settings())
    info = {"file_path": "voice/file_2.oga", "file_size": 100}
    ogg = b"OggS" + b"0" * 100
    with patch("urllib.request.urlopen", side_effect=[_ok(info), _Response(ogg)]):
        assert client.download_voice("v") == ogg
    with (
        patch("urllib.request.urlopen", side_effect=[_ok(info), _Response(JPEG)]),
        pytest.raises(ValueError, match="Unsupported"),
    ):
        client.download_voice("v")


# ----------------------------------------------------------------------------- polling


def test_polling_confirms_each_update_and_hands_messages_to_workers() -> None:
    bot, messenger, _ = _bot()
    stop = threading.Event()
    handled: list[IncomingMessage] = []
    batches = [[_update(5, text="hello"), _update(6, chat_type="group", text="x")], []]

    def get_updates(offset: int) -> list[dict[str, Any]]:
        if not batches:
            stop.set()
            return []
        return batches.pop(0)

    messenger.get_updates.side_effect = get_updates
    messenger.bot_username.return_value = "gridsight_bot"
    with patch.object(bot, "handle", side_effect=handled.append):
        bot.poll(stop)
    offsets = [c.args[0] for c in messenger.get_updates.call_args_list]
    assert offsets == [0, 7, 7]
    assert handled == [IncomingMessage(CHAT, SENDER, "hello")]
    assert bot.username == "gridsight_bot"


def test_polling_backs_off_when_telegram_is_unreachable() -> None:
    bot, messenger, _ = _bot()
    stop = MagicMock()
    stop.is_set.side_effect = [False, False, True]
    messenger.get_updates.side_effect = RuntimeError("Telegram getUpdates failed: timed out")
    bot.poll(stop)
    assert [c.args[0] for c in stop.wait.call_args_list] == [1, 2]


# ----------------------------------------------------------------------------- the bot


class FakeStore:
    def __init__(self) -> None:
        self.links: dict[str, tuple[UUID, str]] = {}
        self.codes: dict[str, UUID] = {}

    def digest(self, purpose: str, value: str) -> str:
        return f"{purpose}:{value}"

    def create_link_code(self, user_id: UUID) -> str:
        self.codes["ABCD2345"] = user_id
        return "ABCD2345"

    def link(self, code: str, sender: str) -> UUID | None:
        user_id = self.codes.pop(code.upper(), None)
        if user_id is not None:
            self.links[sender] = (user_id, "")
        return user_id

    def lookup(self, sender: str) -> tuple[UUID, str] | None:
        return self.links.get(sender)

    def unlink(self, sender: str, user_id: UUID) -> None:
        self.links.pop(sender, None)

    def set_equipment(self, sender: str, equipment_id: str) -> None:
        self.links[sender] = (self.links[sender][0], equipment_id)


def _bot(**settings: Any) -> tuple[TelegramBot, MagicMock, FakeStore]:
    svc = MagicMock()
    svc.settings = _settings(**settings)
    svc.auth.principal_for_user.return_value = USER
    messenger, store = MagicMock(), FakeStore()
    bot = TelegramBot(svc, messenger, store, QueryRateLimiter(20))  # type: ignore[arg-type]
    return bot, messenger, store


def _send(bot: TelegramBot, messenger: MagicMock, text: str = "", **kw: Any) -> str:
    messenger.send_text.reset_mock()
    bot.handle(IncomingMessage(CHAT, SENDER, text, **kw))
    messenger.send_text.assert_called_once()
    assert messenger.send_text.call_args.args[0] == CHAT
    return str(messenger.send_text.call_args.args[1])


def _linked() -> tuple[TelegramBot, MagicMock, FakeStore]:
    bot, messenger, store = _bot()
    store.links[SENDER] = (USER.user_id, "")
    return bot, messenger, store


def test_unlinked_sender_is_told_how_to_link_and_never_reaches_the_assistant() -> None:
    bot, messenger, _ = _bot()
    with patch("gridsight.channels.telegram.ask") as ask:
        assert _send(bot, messenger, "What causes PID?") == NOT_LINKED_TEXT
    ask.assert_not_called()


@pytest.mark.parametrize("command", ["/link abcd2345", "link ABCD2345", "/start ABCD2345"])
def test_link_code_binds_the_sender(command: str) -> None:
    bot, messenger, store = _bot()
    store.codes["ABCD2345"] = USER.user_id
    assert _send(bot, messenger, command).startswith("Linked.")
    assert store.links[SENDER] == (USER.user_id, "")


def test_link_attempts_are_rate_limited() -> None:
    bot, messenger, _ = _bot()
    replies = [_send(bot, messenger, "/link WRONG234") for _ in range(6)]
    assert all("not valid" in r for r in replies[:5])
    assert "Too many link attempts" in replies[5]


def test_inactive_account_gets_no_answer() -> None:
    bot, messenger, _ = _linked()
    bot.svc.auth.principal_for_user.side_effect = AuthError("inactive")
    assert "inactive" in _send(bot, messenger, "What causes PID?")


@pytest.mark.parametrize("word", ["help", "/help", "/start", "/help@gridsight_bot"])
def test_help_with_or_without_slash(word: str) -> None:
    bot, messenger, _ = _linked()
    assert _send(bot, messenger, word) == HELP_TEXT


def test_equipment_scope_follows_permissions() -> None:
    bot, messenger, store = _linked()
    assert "now concern INV-01" in _send(bot, messenger, "/equipment inv-01")
    assert store.links[SENDER][1] == "INV-01"
    assert "no access" in _send(bot, messenger, "/equipment INV-99")
    assert "no longer tied" in _send(bot, messenger, "equipment none")
    assert store.links[SENDER][1] == ""


def test_unlink_forgets_the_sender() -> None:
    bot, messenger, store = _linked()
    assert "no longer linked" in _send(bot, messenger, "/unlink")
    assert SENDER not in store.links


def test_question_runs_with_the_linked_user_and_equipment() -> None:
    bot, messenger, store = _linked()
    store.links[SENDER] = (USER.user_id, "INV-01")
    with patch(
        "gridsight.channels.telegram.ask", return_value={"final_response": "PID is ..."}
    ) as ask:
        assert _send(bot, messenger, "What causes PID?") == "PID is ..."
    assert ask.call_args.args[1:] == (USER, "What causes PID?", "INV-01", [])


def test_photo_is_downloaded_and_sent_with_its_caption() -> None:
    bot, messenger, _ = _linked()
    messenger.download_photo.return_value = JPEG
    with patch("gridsight.channels.telegram.ask", return_value={"final_response": "ok"}) as ask:
        _send(bot, messenger, "Is this PID?", photo_id="large", kind="photo")
    messenger.download_photo.assert_called_once_with("large")
    assert ask.call_args.args[4] == [JPEG]


def test_unreadable_photo_is_reported() -> None:
    bot, messenger, _ = _linked()
    messenger.download_photo.side_effect = ValueError("Unsupported image type")
    with patch("gridsight.channels.telegram.ask") as ask:
        assert "could not be read" in _send(bot, messenger, photo_id="x", kind="photo")
    ask.assert_not_called()


def test_voice_message_is_transcribed_and_its_transcript_shown() -> None:
    bot, messenger, store = _linked()
    store.links[SENDER] = (USER.user_id, "INV-01")
    messenger.download_voice.return_value = b"SPEECH:What causes PID?"
    with patch(
        "gridsight.channels.telegram.ask", return_value={"final_response": "PID is ..."}
    ) as ask:
        reply = _send(bot, messenger, kind="voice", voice_id="v", duration=3)
    assert ask.call_args.args[1:] == (USER, "What causes PID?", "INV-01", [])
    assert reply == 'Heard: "What causes PID?"\n\nPID is ...'


def test_spoken_approve_is_a_question_never_a_command() -> None:
    bot, messenger, _ = _linked()
    approval = {"equipment_id": "INV-01", "title": "t", "description": "d", "token": "x"}
    state = {"final_response": "Proposed.", "pending_approval": {**approval, "approval_id": "y"}}
    with patch("gridsight.channels.telegram.ask", return_value=state):
        _send(bot, messenger, "Open a ticket")
    messenger.download_voice.return_value = b"SPEECH:/approve"
    with patch("gridsight.channels.telegram.ask", return_value={"final_response": "?"}) as ask:
        _send(bot, messenger, kind="voice", voice_id="v", duration=1)
    assert ask.call_args.args[2] == "/approve"  # handled as a question to the assistant
    bot.svc.mcp.create_ticket.assert_not_called()


def test_long_voice_message_is_refused_before_download() -> None:
    bot, messenger, _ = _linked()
    with patch("gridsight.channels.telegram.ask") as ask:
        reply = _send(bot, messenger, kind="voice", voice_id="v", duration=121)
    assert "limited to 120 seconds" in reply
    messenger.download_voice.assert_not_called()
    ask.assert_not_called()


def test_unintelligible_voice_message_is_reported() -> None:
    bot, messenger, _ = _linked()
    messenger.download_voice.return_value = b"wind noise"
    with patch("gridsight.channels.telegram.ask") as ask:
        reply = _send(bot, messenger, kind="voice", voice_id="v", duration=2)
    assert reply.startswith("I could not understand the voice message")
    ask.assert_not_called()


def test_questions_count_against_the_shared_per_user_quota() -> None:
    bot, messenger, _ = _linked()
    bot.query_limiter = QueryRateLimiter(1)
    with patch("gridsight.channels.telegram.ask", return_value={"final_response": "ok"}):
        assert _send(bot, messenger, "first") == "ok"
        assert "Too many questions" in _send(bot, messenger, "second")


def test_busy_assistant_says_so() -> None:
    bot, messenger, _ = _linked()
    with patch("gridsight.channels.telegram.ask", return_value={"overloaded": True}):
        assert _send(bot, messenger, "What causes PID?") == BUSY_TEXT


def test_ticket_is_created_only_after_approve() -> None:
    bot, messenger, _ = _linked()
    approval = {
        "equipment_id": "INV-01",
        "title": "Replace fuse",
        "description": "Blown string fuse",
        "token": "secret-token",
        "approval_id": str(uuid4()),
    }
    state = {"final_response": "Proposed ticket.", "pending_approval": approval}
    with patch("gridsight.channels.telegram.ask", return_value=state):
        reply = _send(bot, messenger, "Open a ticket for the fuse")
    assert "/approve" in reply
    assert "secret-token" not in reply
    bot.svc.mcp.create_ticket.assert_not_called()
    bot.svc.mcp.create_ticket.return_value = {"status_code": "created", "id": "T-1"}
    assert "Ticket created on INV-01 (T-1)" in _send(bot, messenger, "/approve")
    assert bot.svc.mcp.create_ticket.call_args.kwargs["approval_token"] == "secret-token"
    assert "no ticket proposal" in _send(bot, messenger, "/approve")


def test_cancel_drops_the_proposal() -> None:
    bot, messenger, _ = _linked()
    state = {
        "final_response": "Proposed.",
        "pending_approval": {
            "equipment_id": "INV-01",
            "title": "t",
            "description": "d",
            "token": "x",
            "approval_id": "y",
        },
    }
    with patch("gridsight.channels.telegram.ask", return_value=state):
        _send(bot, messenger, "Open a ticket")
    assert "dropped" in _send(bot, messenger, "/cancel")
    bot.svc.mcp.create_ticket.assert_not_called()


def test_failure_still_gets_a_reply() -> None:
    bot, messenger, _ = _linked()
    with patch("gridsight.channels.telegram.ask", side_effect=RuntimeError("boom")):
        assert "something went wrong" in _send(bot, messenger, "What causes PID?")


def test_answer_lists_its_source_pages_and_fits_telegram() -> None:
    evidence = [MagicMock(document_id="iea-pvps-t13", page_number=p) for p in (12, 4, 12)]
    text = format_answer({"final_response": "PID [1].", "retrieved_evidence": evidence})
    assert text.endswith("Sources:\n- iea-pvps-t13, p. 4, 12")
    long = format_answer({"final_response": "x" * 10_000})
    assert len(long) <= MAX_REPLY_CHARS
    assert long.endswith("[Answer shortened: see GridSight]")


def _cite(page: int, element: str) -> str:
    return f"[DOC: IEA-X REV: 1.0+202612250056 PAGE: {page} ELEM: {element}]"


def test_answer_is_readable_on_a_phone() -> None:
    """Numbered references instead of 90-character tags, and no Markdown left in the text."""
    answer = (
        f"## Causes\n**Shading** heats the cell{_cite(44, 'P44-PARA-01')}"
        f"{_cite(44, 'P44-PARA-02')}.\n* 3 * 4 cells\n\n"
        "| Defect | Cause | Risk |\n|---|:--|---|\n"
        f"| **PID** | voltage {_cite(48, 'P48-PARA-01')} | |\n"
    )
    evidence = [MagicMock(document_id="IEA-X", page_number=p) for p in (44, 48, 90)]
    text = format_answer({"final_response": answer, "retrieved_evidence": evidence})
    assert text == (
        "Causes\nShading heats the cell [1].\n- 3 * 4 cells\n\n"
        "- PID\n  Cause: voltage [2]\n\n"
        "Sources:\n[1] IEA-X, p. 44\n[2] IEA-X, p. 48"
    )


def test_long_answer_keeps_its_sources_and_a_refusal_lists_none() -> None:
    evidence = [MagicMock(document_id="IEA-X", page_number=9)]
    long = {"final_response": f"PID {_cite(9, 'P09-PARA-01')} " + "x" * 9000}
    text = format_answer({**long, "retrieved_evidence": evidence})  # type: ignore[typeddict-item]
    assert len(text) <= MAX_REPLY_CHARS
    assert text.endswith("[Answer shortened: see GridSight]\n\nSources:\n[1] IEA-X, p. 9")
    refusal = "I cannot answer: none of the supplied evidence covers this."
    assert format_answer({"final_response": refusal, "retrieved_evidence": evidence}) == refusal


# ----------------------------------------------------------------------------- API route


def test_link_code_route_needs_a_session_and_the_channel() -> None:
    from fastapi.testclient import TestClient

    from gridsight.api.app import app
    from gridsight.application import Services

    services = MagicMock(spec=Services)
    services.auth = MagicMock()
    services.auth.authenticate.side_effect = lambda tok: (
        USER if tok == "good" else (_ for _ in ()).throw(AuthError("bad"))
    )
    services.postgres = MagicMock()
    services.orchestrator = MagicMock()
    services.settings = Settings()  # Telegram off: no poller starts
    app.state.services = services
    bot, _, _ = _bot()
    bot.username = "gridsight_bot"
    session = {"Authorization": "Bearer good"}
    try:
        with TestClient(app) as client:
            assert client.post("/telegram/link-code", headers=session).status_code == 404
            app.state.telegram_bot = bot
            assert client.post("/telegram/link-code").status_code == 401
            body = client.post("/telegram/link-code", headers=session).json()
            assert body["code"] == "ABCD2345"
            assert body["link"] == "https://t.me/gridsight_bot?start=ABCD2345"
    finally:
        del app.state.services
