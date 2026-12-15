"""Unit-test isolation helpers."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator


# Opt-in features a developer's .env or shell may switch on (cloud model chain, Telegram
# channel, LangSmith tracing). Unit tests assume they are off unless a test turns them on.
_OPT_IN_SETTINGS = (
    "LLM_CHAIN",
    "GROQ_API_KEY",
    "TELEGRAM_BOT_TOKEN",
    "LANGSMITH_TRACING",
    "LANGSMITH_API_KEY",
)
_REQUIRED_SECRETS = (
    "POSTGRES_PASSWORD",
    "QDRANT_API_KEY",
    "MINIO_SECRET_KEY",
    "APPROVAL_SECRET_KEY",
)


@pytest.fixture(autouse=True)
def _isolate_settings_from_local_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unit tests see the defaults, not the developer's .env.

    Settings reads .env by default, so a local GROQ_API_KEY or TELEGRAM_BOT_TOKEN would change
    what the unit tests exercise (and they would pass in CI, which has no .env, but fail
    locally). The integration tests keep reading .env: they need the real service secrets.
    """
    from gridsight.config import Settings

    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for name in _OPT_IN_SETTINGS:
        monkeypatch.delenv(name, raising=False)
    for name in _REQUIRED_SECRETS:
        if not os.environ.get(name):
            monkeypatch.setenv(name, f"test-only-{name.lower()}-0123456789abcdef")


@pytest.fixture(autouse=True)
def _clear_streamlit_caches() -> Iterator[None]:
    """st.cache_resource / st.cache_data outlive AppTest instances within one process.

    Without clearing them, a UI test would reuse the services (and mocks) cached by a previous
    test, making results depend on test order.
    """
    try:
        import streamlit as st
    except ImportError:  # the `ui` extra is not installed
        yield
        return
    st.cache_resource.clear()
    st.cache_data.clear()
    yield
    st.cache_resource.clear()
    st.cache_data.clear()
