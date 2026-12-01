"""Unit-test isolation helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator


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
