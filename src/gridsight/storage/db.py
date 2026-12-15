"""Process-wide SQLAlchemy engine registry (one connection pool per DSN)."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING

from sqlalchemy import create_engine

if TYPE_CHECKING:
    from sqlalchemy.engine import Engine

    from gridsight.config import Settings


@lru_cache(maxsize=4)
def _engine_for(dsn: str) -> Engine:
    return create_engine(
        dsn,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=5,
        # Never hang on an unreachable or stuck database: fail the connection after 5 s and
        # any single statement after 60 s (bulk ingestion and purge stay well below this).
        pool_timeout=10,
        connect_args={"connect_timeout": 5, "options": "-c statement_timeout=60000"},
    )


def get_engine(settings: Settings, *, owner: bool = False) -> Engine:
    """Return the shared engine for these settings; adapters must not create their own pools.

    The runtime role (POSTGRES_APP_USER) when configured; `owner=True` for the few jobs that
    need the schema owner (retention purge of the append-only audit log).
    """
    return _engine_for(settings.postgres_dsn if owner else settings.runtime_dsn)
