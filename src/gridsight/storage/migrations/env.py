"""Alembic environment configuration for GridSight.

Reads the database URL from gridsight.config.Settings so that
migrations use the same connection parameters as the application.
"""

from __future__ import annotations

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool, text

# ---------------------------------------------------------------------------
# Alembic Config object — provides access to values in alembic.ini
# ---------------------------------------------------------------------------
config = context.config

# Interpret the config file for Python logging if present
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# ---------------------------------------------------------------------------
# No ORM metadata: migrations are written by hand, so autogenerate is not used
# ---------------------------------------------------------------------------
target_metadata = None


def _get_url() -> str:
    """Resolve the database URL from GridSight settings or alembic.ini."""
    # Prefer the application settings so that .env is the single source of truth
    try:
        from gridsight.config import get_settings

        return get_settings().postgres_dsn
    except Exception:  # noqa: BLE001 - missing settings fall back to alembic.ini
        # Fallback: allow sqlalchemy.url in alembic.ini for CI or manual use
        url = config.get_main_option("sqlalchemy.url")
        if url:
            return url
        raise RuntimeError(
            "Cannot determine database URL. Set POSTGRES_* env vars or "
            "sqlalchemy.url in alembic.ini."
        ) from None


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode — emit SQL to stdout."""
    url = _get_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode — connect to the database."""
    connectable = create_engine(_get_url(), poolclass=pool.NullPool)

    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)

        with context.begin_transaction():
            # Serialize concurrent `alembic upgrade` runs (e.g. several API replicas starting at
            # once); the lock is released automatically at transaction end.
            connection.execute(text("SELECT pg_advisory_xact_lock(7261100)"))
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
