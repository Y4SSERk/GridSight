"""Unit tests for GridSight configuration."""

from __future__ import annotations

import pytest

from gridsight.config import Settings, get_settings

STRONG = {
    "postgres_password": "strong-pg-password",
    "minio_secret_key": "strong-minio-password",
    "qdrant_api_key": "strong-qdrant-key",
    "approval_secret_key": "a" * 40,
}


def test_defaults() -> None:
    settings = Settings(**STRONG, _env_file=None)  # type: ignore[arg-type]
    assert settings.max_model_calls == 6
    assert settings.query_timeout_seconds == 240
    assert settings.text_embedding_model == "BAAI/bge-m3"
    assert "postgresql+psycopg2://" in settings.postgres_dsn


def test_budget_override() -> None:
    settings = Settings(  # type: ignore[arg-type]
        **STRONG, max_model_calls=5, query_timeout_seconds=45, _env_file=None
    )
    assert settings.max_model_calls == 5
    assert settings.query_timeout_seconds == 45


@pytest.mark.parametrize(
    "override",
    [
        {"postgres_password": "changeme_pg"},
        {"approval_secret_key": "too-short"},
        {"qdrant_api_key": ""},
    ],
)
def test_weak_or_missing_secrets_are_refused(override: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="refuses missing, default or weak secrets"):
        Settings(**{**STRONG, **override}, _env_file=None)  # type: ignore[arg-type]


def test_get_settings_factory() -> None:
    assert isinstance(get_settings(), Settings)
