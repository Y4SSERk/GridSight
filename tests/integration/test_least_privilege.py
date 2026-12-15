"""The runtime role reads and writes data but cannot change the schema or rewrite the audit log."""

from __future__ import annotations

import secrets

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import ProgrammingError

from gridsight.config import Settings
from gridsight.storage.roles import ensure_app_login_role

pytestmark = pytest.mark.integration

ROLE = "gridsight_test_runtime"


@pytest.fixture
def runtime_engine(settings, pg_engine):
    app_settings = Settings(
        postgres_db=settings.postgres_db,
        postgres_app_user=ROLE,
        postgres_app_password=secrets.token_urlsafe(24),
    )
    assert ensure_app_login_role(app_settings) == ROLE
    ensure_app_login_role(app_settings)  # idempotent: a second run only resets the password
    engine = create_engine(app_settings.runtime_dsn)
    yield engine
    engine.dispose()
    with pg_engine.begin() as conn:
        conn.execute(text(f"DROP OWNED BY {ROLE}"))
        conn.execute(text(f"DROP ROLE IF EXISTS {ROLE}"))


def _denied(engine, statement: str) -> bool:  # type: ignore[no-untyped-def]
    try:
        with engine.begin() as conn:
            conn.execute(text(statement))
    except ProgrammingError as exc:
        return "permission denied" in str(exc) or "must be owner" in str(exc)
    return False


def test_runtime_role_reads_writes_rows_and_appends_audit(runtime_engine) -> None:
    with runtime_engine.begin() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM users")).scalar() is not None
        conn.execute(
            text("UPDATE telegram_links SET equipment_id = '' WHERE sender_digest = :s"),
            {"s": "privilege-test"},
        )
        conn.execute(text("DELETE FROM telegram_link_codes WHERE code_digest = :c"), {"c": "x"})
        conn.execute(text("INSERT INTO audit_log (action, details) VALUES ('TEST', '{}')"))


def test_runtime_role_cannot_rewrite_the_audit_log(runtime_engine) -> None:
    assert _denied(runtime_engine, "DELETE FROM audit_log WHERE action = 'TEST'")
    assert _denied(runtime_engine, "UPDATE audit_log SET action = 'FORGED'")


def test_runtime_role_cannot_change_the_schema(runtime_engine) -> None:
    assert _denied(runtime_engine, "CREATE TABLE intruder (id int)")
    assert _denied(runtime_engine, "DROP TABLE tickets")
    assert _denied(runtime_engine, "ALTER TABLE users ADD COLUMN intruder int")
    assert _denied(runtime_engine, "TRUNCATE sessions")
    assert _denied(runtime_engine, "UPDATE alembic_version SET version_num = '000'")
