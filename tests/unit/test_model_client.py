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


def _only_provider(chain: object) -> object:
    """The single client of a one-provider chain (the default chain is Ollama alone)."""
    from gridsight.orchestration.model_chain import ModelChain

    assert isinstance(chain, ModelChain) and chain.names == ["ollama"]
    return chain._providers[0].client


def test_get_model_client_returns_ollama_for_configured_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import MagicMock

    monkeypatch.setattr(OllamaModelClient, "_verify_connectivity", lambda self: None)
    settings = MagicMock(
        llm_providers=["ollama"], ollama_base_url="http://ollama:11434/", ollama_model="llama3.2:3b"
    )
    client = _only_provider(get_model_client(settings))
    assert isinstance(client, OllamaModelClient)
    assert (client.base_url, client.model) == ("http://ollama:11434", "llama3.2:3b")


def _captured_options(monkeypatch: pytest.MonkeyPatch, client: OllamaModelClient) -> dict:
    """Run one generate() against a fake Ollama and return the options it sent."""
    import io
    import json
    import urllib.request

    sent: dict = {}

    def fake_urlopen(req, timeout=None):  # type: ignore[no-untyped-def]
        sent.update(json.loads(req.data))
        return io.BytesIO(json.dumps({"message": {"content": "ok"}}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert client.generate([{"role": "user", "content": "q"}]) == "ok"
    return sent["options"]


def test_num_thread_is_sent_only_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(OllamaModelClient, "_verify_connectivity", lambda self: None)
    assert "num_thread" not in _captured_options(monkeypatch, OllamaModelClient())
    options = _captured_options(monkeypatch, OllamaModelClient(num_thread=6))
    assert options["num_thread"] == 6


def test_get_model_client_passes_num_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import MagicMock

    monkeypatch.setattr(OllamaModelClient, "_verify_connectivity", lambda self: None)
    settings = MagicMock(
        llm_providers=["ollama"], ollama_base_url="http://ollama:11434", ollama_num_thread=8
    )
    client = _only_provider(get_model_client(settings))
    assert isinstance(client, OllamaModelClient)
    assert client.num_thread == 8
