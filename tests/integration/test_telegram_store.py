"""Telegram link store on PostgreSQL: single-use codes, digests only, audited."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from sqlalchemy import text

from gridsight.channels.telegram import TelegramStore

pytestmark = pytest.mark.integration

TECH = UUID("a0000000-0000-0000-0000-000000000001")
SENDER = "987654321"


@pytest.fixture
def store(pg_engine):  # type: ignore[no-untyped-def]
    store = TelegramStore(pg_engine, "test-secret-for-telegram-store")
    yield store
    with pg_engine.begin() as conn:
        conn.execute(text("DELETE FROM telegram_links"))
        conn.execute(text("DELETE FROM telegram_link_codes"))


def test_code_links_once_and_only_digests_are_stored(store, pg_engine) -> None:  # type: ignore[no-untyped-def]
    code = store.create_link_code(TECH)
    assert store.link(code.lower(), SENDER) == TECH
    assert store.lookup(SENDER) == (TECH, "")
    assert store.link(code, "111") is None  # single use
    with pg_engine.connect() as conn:
        rows = conn.execute(text("SELECT sender_digest, user_id FROM telegram_links")).all()
        actions = {
            r[0]
            for r in conn.execute(
                text("SELECT action FROM audit_log WHERE action LIKE 'TELEGRAM_%'")
            )
        }
    assert [(r[0], UUID(str(r[1]))) for r in rows] == [(store.digest("sender", SENDER), TECH)]
    assert SENDER not in rows[0][0]
    assert {"TELEGRAM_LINK_CODE", "TELEGRAM_LINKED", "TELEGRAM_LINK_FAILED"} <= actions


def test_new_code_replaces_the_old_and_expired_codes_fail(store, pg_engine) -> None:  # type: ignore[no-untyped-def]
    first = store.create_link_code(TECH)
    second = store.create_link_code(TECH)
    assert store.link(first, SENDER) is None
    with pg_engine.begin() as conn:
        conn.execute(
            text("UPDATE telegram_link_codes SET expires_at = :t"),
            {"t": datetime.now(UTC) - timedelta(seconds=1)},
        )
    assert store.link(second, SENDER) is None


def test_equipment_and_unlink(store) -> None:  # type: ignore[no-untyped-def]
    store.link(store.create_link_code(TECH), SENDER)
    store.set_equipment(SENDER, "PV-SITE-01")
    assert store.lookup(SENDER) == (TECH, "PV-SITE-01")
    store.unlink(SENDER, TECH)
    assert store.lookup(SENDER) is None
