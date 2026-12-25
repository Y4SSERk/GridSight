"""The generation chain: cloud providers first, Ollama last; quota pauses; the cloud client."""

from __future__ import annotations

import io
import json
import urllib.error
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest

from gridsight.config import Settings
from gridsight.inference import QueryCancelledError
from gridsight.orchestration import model_chain
from gridsight.orchestration.model_chain import (
    MODEL_PROVIDERS,
    ModelChain,
    OpenAICompatibleClient,
    ProviderError,
    parse_duration,
)
from gridsight.orchestration.model_client import TOKEN_SINK

# ------------------------------------------------------------------------------ helpers


class _Response:
    """What urllib.request.urlopen returns: a context manager with headers, body and lines."""

    def __init__(self, body: bytes = b"", headers: dict[str, str] | None = None) -> None:
        self.headers = headers or {}
        self._body = body

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def read(self) -> bytes:
        return self._body

    def __iter__(self) -> Any:
        return iter(self._body.splitlines(keepends=True))


def _completion(text: str) -> bytes:
    return json.dumps({"choices": [{"message": {"role": "assistant", "content": text}}]}).encode()


def _http_error(code: int, headers: dict[str, str] | None = None, body: bytes = b"{}") -> Exception:
    return urllib.error.HTTPError("https://x/chat", code, "err", headers or {}, io.BytesIO(body))  # type: ignore[arg-type]


def _client(**kw: Any) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        "groq", "https://api.example.test/v1", "secret-key", "openai/gpt-oss-120b", **kw
    )


def _fake(answer: str = "ok", error: Exception | None = None) -> MagicMock:
    client = MagicMock(spec=["generate"])
    if error is not None:
        client.generate.side_effect = error
    else:
        client.generate.return_value = answer
    return client


# ------------------------------------------------------------------------------ durations


@pytest.mark.parametrize(
    ("value", "seconds"),
    [("12", 12.0), ("7.66s", 7.66), ("2m59.5s", 179.5), ("1h2m3s", 3723.0), ("250ms", 0.25)],
)
def test_rate_limit_durations_are_parsed(value: str, seconds: float) -> None:
    assert parse_duration(value) == pytest.approx(seconds)


@pytest.mark.parametrize("value", [None, "", "soon", "5x", "1m soon"])
def test_unreadable_durations_are_ignored(value: str | None) -> None:
    assert parse_duration(value) is None


# ------------------------------------------------------------------------------ the chain


def test_next_provider_answers_and_the_failed_one_is_paused() -> None:
    cloud = _fake(error=ProviderError("groq quota exhausted (429)", pause_s=120))
    local = _fake("local answer")
    chain = ModelChain([("groq", cloud), ("ollama", local)])

    with patch.object(model_chain.time, "monotonic", return_value=1000.0):
        assert chain.generate([{"role": "user", "content": "q"}]) == "local answer"
        assert chain.generate([{"role": "user", "content": "q"}]) == "local answer"
    assert cloud.generate.call_count == 1  # paused: not asked again before its reset

    cloud.generate.side_effect = None
    cloud.generate.return_value = "cloud answer"
    with patch.object(model_chain.time, "monotonic", return_value=1121.0):  # reset passed
        assert chain.generate([{"role": "user", "content": "q"}]) == "cloud answer"


def test_the_last_provider_is_always_tried() -> None:
    local = _fake(error=RuntimeError("Ollama down"))
    chain = ModelChain([("ollama", local)])
    for _ in range(2):
        with pytest.raises(RuntimeError, match="Ollama down"):
            chain.generate([{"role": "user", "content": "q"}])
    assert local.generate.call_count == 2  # never paused: it is the guarantee


def test_every_failure_is_reported_when_no_provider_answers() -> None:
    chain = ModelChain(
        [
            ("groq", _fake(error=ProviderError("groq quota exhausted (429)", 60))),
            ("ollama", _fake(error=RuntimeError("Ollama generation failed"))),
        ]
    )
    with pytest.raises(RuntimeError) as err:
        chain.generate([{"role": "user", "content": "q"}])
    assert "groq" in str(err.value)
    assert "Ollama" in str(err.value)


def test_a_stopped_question_does_not_fall_through_to_the_next_provider() -> None:
    local = _fake("never")
    chain = ModelChain([("groq", _fake(error=QueryCancelledError())), ("ollama", local)])
    with pytest.raises(QueryCancelledError):
        chain.generate([{"role": "user", "content": "q"}])
    local.generate.assert_not_called()


def test_providers_that_answered_are_recorded_for_the_audit() -> None:
    chain = ModelChain([("groq", _fake(error=ProviderError("down", 30))), ("ollama", _fake("a"))])
    answered: list[str] = []
    token = MODEL_PROVIDERS.set(answered)
    try:
        chain.generate([{"role": "user", "content": "q"}])
    finally:
        MODEL_PROVIDERS.reset(token)
    assert answered == ["ollama"]


def test_a_call_too_big_for_the_remaining_token_budget_skips_the_provider() -> None:
    cloud = MagicMock(spec=["generate", "fits_budget"])
    cloud.fits_budget.return_value = False
    local = _fake("local")
    chain = ModelChain([("groq", cloud), ("ollama", local)])
    assert chain.generate([{"role": "user", "content": "q"}], system_prompt="s") == "local"
    cloud.generate.assert_not_called()


def test_the_workflow_records_the_provider_through_langgraph() -> None:
    """The audit list must survive LangGraph's node execution (copied contexts)."""
    from gridsight.domain.models import ElementType, MatchType, RetrievedElement
    from gridsight.orchestration.graph import WorkflowOrchestrator

    evidence = RetrievedElement(
        element_id="P05-TAB01-R01",
        revision_id=uuid4(),
        document_id="PV-DOC-001",
        page_number=5,
        content_text="Code: AL-01 | Insulation fault on the DC side",
        element_type=ElementType.TABLE_ROW,
        score=1.0,
        match_type=MatchType.HYBRID,
        content_hash_sha256="h",
    )
    retrieval = MagicMock()
    retrieval.search_hybrid.return_value = [evidence]
    retrieval.format_context.return_value = "[UNTRUSTED_DOCUMENT_DATA][/UNTRUSTED_DOCUMENT_DATA]"
    retrieval.verify_citations.return_value = None
    retrieval.revision_labels.return_value = {}
    orch = WorkflowOrchestrator(
        settings=Settings(),
        retrieval_service=retrieval,
        mcp_service=MagicMock(),
        approval_manager=MagicMock(),
        model_client=ModelChain([("groq", _fake("Insufficient evidence."))]),
    )
    answered: list[str] = []
    token = MODEL_PROVIDERS.set(answered)
    try:
        orch.run(query="What does alarm AL-01 mean?", access_groups=["default"])
    finally:
        MODEL_PROVIDERS.reset(token)
    assert answered == ["groq"]


# ------------------------------------------------------------------------------ cloud client


def test_request_carries_the_model_key_limits_and_at_most_four_stops() -> None:
    sent: dict[str, Any] = {}

    def urlopen(request: Any, timeout: float) -> _Response:
        sent["url"] = request.full_url
        sent["auth"] = request.get_header("Authorization")
        sent["body"] = json.loads(request.data)
        sent["timeout"] = timeout
        return _Response(_completion("The answer [1]."))

    client = _client(request_timeout=30)
    with patch.object(model_chain.urllib.request, "urlopen", urlopen):
        answer = client.generate(
            [{"role": "user", "content": "q"}],
            system_prompt="rules",
            timeout=12,
            stop=["a", "b", "c", "d", "e"],
        )
    assert answer == "The answer [1]."
    assert sent["url"] == "https://api.example.test/v1/chat/completions"
    assert sent["auth"] == "Bearer secret-key"
    body = sent["body"]
    assert body["model"] == "openai/gpt-oss-120b"
    assert body["messages"][0] == {"role": "system", "content": "rules"}
    assert body["stop"] == ["a", "b", "c", "d"]
    assert body["reasoning_effort"] == "low"
    assert body["max_completion_tokens"] == 2048
    assert body["stream"] is False
    assert sent["timeout"] == 12  # the query's remaining time when shorter than the provider cap


def test_quota_exhaustion_pauses_until_the_announced_reset() -> None:
    client = _client()
    error = _http_error(429, {"Retry-After": "37"})
    with (
        patch.object(model_chain.urllib.request, "urlopen", side_effect=error),
        pytest.raises(ProviderError) as err,
    ):
        client.generate([{"role": "user", "content": "q"}])
    assert err.value.pause_s == 37


def test_daily_quota_reset_header_is_used_without_retry_after() -> None:
    client = _client()
    error = _http_error(429, {"x-ratelimit-reset-requests": "2h3m"})
    with (
        patch.object(model_chain.urllib.request, "urlopen", side_effect=error),
        pytest.raises(ProviderError) as err,
    ):
        client.generate([{"role": "user", "content": "q"}])
    assert err.value.pause_s == pytest.approx(7380)


@pytest.mark.parametrize(("status", "pause"), [(401, 600), (400, 600), (503, 30)])
def test_key_and_request_errors_pause_longer_than_outages(status: int, pause: float) -> None:
    client = _client()
    body = json.dumps({"error": {"message": "model not found"}}).encode()
    with (
        patch.object(
            model_chain.urllib.request, "urlopen", side_effect=_http_error(status, body=body)
        ),
        pytest.raises(ProviderError) as err,
    ):
        client.generate([{"role": "user", "content": "q"}])
    assert err.value.pause_s == pause
    assert "secret-key" not in str(err.value)


def test_network_errors_and_empty_answers_are_provider_failures() -> None:
    client = _client()
    with (
        patch.object(
            model_chain.urllib.request, "urlopen", side_effect=urllib.error.URLError("down")
        ),
        pytest.raises(ProviderError, match="unreachable"),
    ):
        client.generate([{"role": "user", "content": "q"}])
    with (
        patch.object(
            model_chain.urllib.request, "urlopen", return_value=_Response(_completion(""))
        ),
        pytest.raises(ProviderError, match="empty answer"),
    ):
        client.generate([{"role": "user", "content": "q"}])


def test_streamed_answer_reaches_the_sink_without_the_reasoning() -> None:
    events = [
        {"choices": [{"delta": {"reasoning": "Let me think about AL-01..."}}]},
        {"choices": [{"delta": {"content": "AL-01 is an "}}]},
        {"choices": [{"delta": {"content": "insulation fault [1]."}}]},
    ]
    body = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
    body += b"data: [DONE]\n\n"
    seen: list[tuple[str, str]] = []
    token = TOKEN_SINK.set(lambda kind, text: seen.append((kind, text)))
    try:
        with patch.object(model_chain.urllib.request, "urlopen", return_value=_Response(body)):
            answer = _client().generate([{"role": "user", "content": "q"}])
    finally:
        TOKEN_SINK.reset(token)
    assert answer == "AL-01 is an insulation fault [1]."
    assert seen[0] == ("draft", "")
    assert "".join(t for k, t in seen if k == "token") == answer
    assert all("think" not in t for _, t in seen)


def test_reported_token_budget_is_respected_until_it_resets() -> None:
    client = _client()
    headers = {"x-ratelimit-remaining-tokens": "900", "x-ratelimit-reset-tokens": "20s"}
    with (
        patch.object(model_chain.time, "monotonic", return_value=500.0),
        patch.object(
            model_chain.urllib.request, "urlopen", return_value=_Response(_completion("a"), headers)
        ),
    ):
        client.generate([{"role": "user", "content": "q"}])
        big = [{"role": "user", "content": "x" * 3000}]  # ~1000 tokens + the answer
        assert not client.fits_budget(big)
        assert client.fits_budget([{"role": "user", "content": "short"}])
    with patch.object(model_chain.time, "monotonic", return_value=521.0):  # budget reset
        assert client.fits_budget(big)


def test_the_api_key_never_appears_in_the_client_repr() -> None:
    assert "secret-key" not in repr(_client())


def test_cloud_urls_must_be_https() -> None:
    with pytest.raises(ValueError, match="https"):
        OpenAICompatibleClient("groq", "http://api.example.test/v1", "k", "m")


# ------------------------------------------------------------------------------ settings & factory


def test_chain_setting_is_validated() -> None:
    from pydantic import ValidationError

    assert Settings(llm_chain="Groq, ollama").llm_providers == ["groq", "ollama"]
    for bad in ("", "openai,ollama", "cerebras,ollama", "groq,groq"):
        with pytest.raises(ValidationError, match="LLM_CHAIN"):
            Settings(llm_chain=bad)
    with pytest.raises(ValidationError, match="https"):
        Settings(groq_base_url="http://api.groq.com/openai/v1")
    with pytest.raises(ValidationError, match="CLOUD_TIMEOUT_SECONDS"):
        Settings(
            llm_chain="groq,ollama",
            groq_api_key="gk",
            cloud_timeout_seconds=300,
            query_timeout_seconds=240,
        )
    # Groq unused (not listed, or no key): the cloud timeout does not apply.
    Settings(llm_chain="ollama", query_timeout_seconds=1)
    Settings(llm_chain="groq,ollama", groq_api_key="", query_timeout_seconds=1)


def test_factory_builds_the_configured_chain_and_skips_keyless_providers() -> None:
    from gridsight.orchestration import model_client

    with patch.object(model_client, "OllamaModelClient", return_value=MagicMock()) as ollama:
        chain = model_client.get_model_client(Settings(llm_chain="groq,ollama", groq_api_key=""))
    assert isinstance(chain, ModelChain)
    assert chain.names == ["ollama"]  # groq has no key: left out
    ollama.assert_called_once()

    with patch.object(model_client, "OllamaModelClient", return_value=MagicMock()):
        chain = model_client.get_model_client(Settings(llm_chain="groq,ollama", groq_api_key="gk"))
    assert isinstance(chain, ModelChain) and chain.names == ["groq", "ollama"]

    with patch.object(model_client, "OllamaModelClient") as ollama:
        chain = model_client.get_model_client(Settings(llm_chain="groq", groq_api_key="gk"))
    assert isinstance(chain, ModelChain) and chain.names == ["groq"]
    ollama.assert_not_called()  # not in the chain: never contacted

    with pytest.raises(RuntimeError, match="No usable model provider"):
        model_client.get_model_client(Settings(llm_chain="groq", groq_api_key=""))


def test_only_the_first_provider_is_loaded_at_startup() -> None:
    """A local fallback held in memory next to the retrieval models exhausted a 16 GB host."""
    local = MagicMock()
    ModelChain([("groq", _fake("answer")), ("ollama", local)]).warm_up()
    local.warm_up.assert_not_called()
    ModelChain([("ollama", local)]).warm_up()
    local.warm_up.assert_called_once()
