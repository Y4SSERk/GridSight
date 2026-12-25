"""Login role of the application at runtime (least privilege), created by the schema owner.

Migration 007 defines the rights of the `gridsight_app` group role. This module creates (or
updates the password of) the login role named by POSTGRES_APP_USER and makes it a member, so
that no password ever appears in a migration. Run it as the owner: `gridsight db-app-role`.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from psycopg2 import sql

from gridsight.storage.db import get_engine

if TYPE_CHECKING:
    from gridsight.config import Settings

APP_GROUP_ROLE = "gridsight_app"  # created by migration 007
_ROLE_NAME = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


def ensure_app_login_role(settings: Settings) -> str:
    """Create or update the runtime login role; returns its name. Needs CREATEROLE (owner)."""
    name, password = settings.postgres_app_user, settings.postgres_app_password
    if not name:
        raise ValueError("Set POSTGRES_APP_USER and POSTGRES_APP_PASSWORD first")
    if not _ROLE_NAME.fullmatch(name):
        raise ValueError("POSTGRES_APP_USER must be lowercase letters, digits and _")
    engine = get_engine(settings, owner=True)
    raw = engine.raw_connection()
    try:
        cur = raw.cursor()
        cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (APP_GROUP_ROLE,))
        if cur.fetchone() is None:
            raise RuntimeError("Role gridsight_app is missing: run `alembic upgrade head` first")
        cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (name,))
        verb = "ALTER" if cur.fetchone() else "CREATE"
        # DDL takes no bind parameters: identifier and password are quoted by psycopg2.
        cur.execute(
            sql.SQL(
                "{} ROLE {} LOGIN INHERIT NOSUPERUSER NOCREATEDB NOCREATEROLE PASSWORD {}"
            ).format(sql.SQL(verb), sql.Identifier(name), sql.Literal(password))
        )
        cur.execute(
            sql.SQL("GRANT {} TO {}").format(sql.Identifier(APP_GROUP_ROLE), sql.Identifier(name))
        )
        raw.commit()
    finally:
        raw.close()
    return name
