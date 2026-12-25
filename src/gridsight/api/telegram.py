"""Telegram link codes for logged-in users (the bot itself polls Telegram: no webhook here).

Answers 404 while Telegram is not configured.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request

from gridsight.api.deps import UserDep
from gridsight.channels.telegram import LINK_CODE_TTL, TelegramBot

router = APIRouter(prefix="/telegram", tags=["telegram"])


@router.post("/link-code")
def link_code(request: Request, user: UserDep) -> dict[str, Any]:
    """A one-time code to link the caller's Telegram account: send `/link <code>` to the bot."""
    bot: TelegramBot | None = getattr(request.app.state, "telegram_bot", None)
    if bot is None:
        raise HTTPException(404, "Telegram is not configured")
    code = bot.store.create_link_code(user.user_id)
    return {
        "code": code,
        "expires_in_seconds": int(LINK_CODE_TTL.total_seconds()),
        "bot_username": bot.username,
        # Opening it in Telegram sends "/start <code>" to the bot: one tap to link.
        "link": f"https://t.me/{bot.username}?start={code}" if bot.username else "",
    }
