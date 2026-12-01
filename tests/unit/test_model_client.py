"""Unit tests for the Ollama model client factory and the budget tracker."""

from __future__ import annotations

import pytest

from gridsight.orchestration.model_client import (
    BudgetTracker,
    OllamaModelClient,
    get_model_client,
)


def test_budget_tracker_enforces_maximum_calls():
    tracker = BudgetTracker(max_calls=2)
    assert tracker.remaining == 2

    tracker.increment()
    assert tracker.remaining == 1

    tracker.increment()
    assert tracker.remaining == 0

    with pytest.raises(RuntimeError, match="Query budget exhausted"):
        tracker.increment()


def test_get_model_client_returns_ollama_for_configured_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import MagicMock

    monkeypatch.setattr(OllamaModelClient, "_verify_connectivity", lambda self: None)
    settings = MagicMock(ollama_base_url="http://ollama:11434/", ollama_model="llama3.2:3b")
    client = get_model_client(settings)
    assert isinstance(client, OllamaModelClient)
    assert (client.base_url, client.model) == ("http://ollama:11434", "llama3.2:3b")
