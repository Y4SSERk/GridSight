"""Generation across several providers: cloud models first, the local Ollama model last.

`ModelChain` asks each provider in order and moves to the next when one fails or is out of
quota; the last provider (normally Ollama) is always tried, so a question is answered while any
provider still works. A provider that failed is skipped for a while (its quota reset time, or
a short pause for an outage) instead of being retried on every question.

`OpenAICompatibleClient` talks to any OpenAI-compatible chat-completions API (Groq).
Only text reaches a provider: the question, the evidence excerpts and any maintenance history
in the prompt. Uploaded photos are used for retrieval only and never sent to a model.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from gridsight.inference import ModelBusyError, QueryCancelledError, raise_if_cancelled
from gridsight.observability import METRICS
from gridsight.orchestration.model_client import TOKEN_SINK, visible_text

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from gridsight.orchestration.model_client import ModelClient

logger = logging.getLogger(__name__)

# The providers that answered during the current request, in call order (the application
# sets a list per question and journals it; nothing is recorded when it is unset).
MODEL_PROVIDERS: ContextVar[list[str] | None] = ContextVar(
    "gridsight_model_providers", default=None
)

# OpenAI-compatible APIs accept at most 4 stop sequences (Groq's documented limit).
_MAX_STOP_SEQUENCES = 4
# Pause after an outage (5xx, timeout, network error): long enough to stop hammering it.
_OUTAGE_PAUSE_S = 30.0
# Pause after a rejected key or a request the provider refuses (a configuration problem).
_CONFIG_PAUSE_S = 600.0
# Pause after a 429 that names no reset time.
_DEFAULT_QUOTA_PAUSE_S = 60.0
# A quota pause never exceeds a day (daily quotas are the longest the providers use).
_MAX_PAUSE_S = 86_400.0
# Expected answer length used to judge whether a call fits a provider's remaining token budget.
_EXPECTED_ANSWER_TOKENS = 600

_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")


def parse_duration(value: str | None) -> float | None:
    """Seconds from a rate-limit header: "12", "7.66s", "2m59.56s", "1h2m3s" or "250ms"."""
    if not value:
        return None
    text = value.strip().lower()
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    parts = _DURATION_PART.findall(text)
    if not parts or "".join(n + u for n, u in parts) != text:
        return None
    scale = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}
    return sum(float(n) * scale[u] for n, u in parts)


class ProviderError(RuntimeError):
    """A provider could not answer; `pause_s` says how long to skip it."""

    def __init__(self, message: str, pause_s: float) -> None:
        super().__init__(message)
        self.pause_s = min(max(pause_s, 0.0), _MAX_PAUSE_S)


@dataclass
class _TokenBudget:
    """What the provider last reported about its per-minute token budget."""

    remaining: int | None = None
    resets_at: float = 0.0


class OpenAICompatibleClient:
    """A chat-completions client for an OpenAI-compatible provider (Groq)."""

    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str,
        model: str,
        max_completion_tokens: int = 2048,
        reasoning_effort: str = "low",
        request_timeout: float = 30.0,
    ) -> None:
        if not base_url.startswith("https://"):
            raise ValueError(f"{name}: the API URL must be https:// (it carries an API key)")
        if not api_key:
            raise ValueError(f"{name}: no API key")
        self.name = name
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.model = model
        self.max_completion_tokens = max_completion_tokens
        self.reasoning_effort = reasoning_effort
        self.request_timeout = request_timeout
        self._budget = _TokenBudget()
        self._lock = threading.Lock()

    def __repr__(self) -> str:  # never show the key
        return f"OpenAICompatibleClient(name={self.name!r}, model={self.model!r})"

    # ---------------------------------------------------------------- budget

    def fits_budget(self, messages: list[dict[str, str]]) -> bool:
        """False when the provider said its per-minute token budget cannot hold this call."""
        with self._lock:
            remaining, resets_at = self._budget.remaining, self._budget.resets_at
        if remaining is None or time.monotonic() >= resets_at:
            return True
        needed = sum(len(m.get("content", "")) for m in messages) // 3 + _EXPECTED_ANSWER_TOKENS
        return needed <= remaining

    def _record_budget(self, headers: Mapping[str, str]) -> None:
        remaining = headers.get("x-ratelimit-remaining-tokens")
        reset = parse_duration(headers.get("x-ratelimit-reset-tokens"))
        if remaining is None or not remaining.strip().isdigit():
            return
        with self._lock:
            self._budget = _TokenBudget(int(remaining), time.monotonic() + (reset or 60.0))

    # ---------------------------------------------------------------- generation

    def generate(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        timeout: float | None = None,
        stop: list[str] | None = None,
    ) -> str:
        """One chat completion, streamed to TOKEN_SINK when a caller listens.

        Raises ProviderError (with how long to skip this provider) on any failure.
        """
        chat = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + list(
            messages
        )
        sink = TOKEN_SINK.get()
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": chat,
            "temperature": 0.2,
            "max_completion_tokens": self.max_completion_tokens,
            "stream": sink is not None,
        }
        if stop:
            payload["stop"] = stop[:_MAX_STOP_SEQUENCES]
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        effective = max(1.0, min(self.request_timeout, timeout or self.request_timeout))
        request = urllib.request.Request(  # noqa: S310 - https URL, checked in __init__
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "text/event-stream" if sink else "application/json",
                "User-Agent": "gridsight",
            },
            method="POST",
        )
        try:
            # B310/S310: the URL is checked to be https in __init__.
            with urllib.request.urlopen(request, timeout=effective) as resp:  # noqa: S310  # nosec B310
                self._record_budget(_lower_headers(resp.headers))
                if sink is None:
                    body = json.loads(resp.read().decode("utf-8"))
                    content = str(body["choices"][0]["message"].get("content") or "")
                else:
                    content = self._read_stream(resp, sink, time.monotonic() + effective)
        except urllib.error.HTTPError as exc:
            raise self._http_error(exc) from exc
        except QueryCancelledError, ProviderError:
            raise
        except (TimeoutError, urllib.error.URLError, OSError) as exc:
            raise ProviderError(f"{self.name} unreachable: {exc}", _OUTAGE_PAUSE_S) from exc
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError(
                f"{self.name} sent an unreadable reply: {exc}", _OUTAGE_PAUSE_S
            ) from exc
        answer = visible_text(content).strip()
        if not answer:
            # A reasoning model can spend its whole token allowance thinking.
            raise ProviderError(f"{self.name} returned an empty answer", _OUTAGE_PAUSE_S)
        return answer

    def _http_error(self, exc: urllib.error.HTTPError) -> ProviderError:
        """Turn an HTTP error into how long to skip this provider."""
        headers = _lower_headers(exc.headers)
        status = exc.code
        if status == 429:
            pause = (
                parse_duration(headers.get("retry-after"))
                or parse_duration(headers.get("x-ratelimit-reset-requests"))
                or parse_duration(headers.get("x-ratelimit-reset-tokens"))
                or _DEFAULT_QUOTA_PAUSE_S
            )
            return ProviderError(f"{self.name} quota exhausted (429)", pause)
        detail = _error_detail(exc)
        if status in (401, 403):
            logger.error("%s rejected the API key (%d): %s", self.name, status, detail)
            return ProviderError(f"{self.name} rejected the API key ({status})", _CONFIG_PAUSE_S)
        if 400 <= status < 500:
            logger.error("%s refused the request (%d): %s", self.name, status, detail)
            return ProviderError(f"{self.name} refused the request ({status})", _CONFIG_PAUSE_S)
        return ProviderError(f"{self.name} server error ({status})", _OUTAGE_PAUSE_S)

    def _read_stream(self, resp: Any, sink: Callable[[str, str], None], deadline: float) -> str:
        """Read server-sent events, forwarding the visible answer text as it arrives."""
        sink("draft", "")
        parts: list[str] = []
        shown = ""
        for raw in resp:
            raise_if_cancelled()  # leaving the loop closes the connection: generation stops
            if time.monotonic() > deadline:
                raise TimeoutError("generation exceeded its time limit")
            line = raw.decode("utf-8").strip() if isinstance(raw, bytes) else str(raw).strip()
            if not line.startswith("data:"):
                continue
            data = line[len("data:") :].strip()
            if data == "[DONE]":
                break
            event = json.loads(data)
            if event.get("error"):
                raise ProviderError(f"{self.name} stream error: {event['error']}", _OUTAGE_PAUSE_S)
            for choice in event.get("choices") or []:
                # Only the answer: a reasoning model's `delta.reasoning` is never shown.
                parts.append(str((choice.get("delta") or {}).get("content") or ""))
            visible = visible_text("".join(parts))
            if visible.startswith(shown) and len(visible) > len(shown):
                sink("token", visible[len(shown) :])
                shown = visible
        return "".join(parts)


def _lower_headers(headers: Any) -> dict[str, str]:
    """HTTP headers as a plain dict with lower-case names (header names are case-insensitive)."""
    return {str(k).lower(): str(v) for k, v in (headers.items() if headers else [])}


def _error_detail(exc: urllib.error.HTTPError) -> str:
    """The provider's error message, shortened for the log (never the request or the key)."""
    try:
        body = json.loads(exc.read().decode("utf-8", errors="replace"))
        error = body.get("error", body)
        message = error.get("message", error) if isinstance(error, dict) else error
        return str(message)[:300]
    except ValueError, OSError, AttributeError:
        return ""


@dataclass
class _Provider:
    name: str
    client: ModelClient
    paused_until: float = 0.0


class ModelChain:
    """Answers with the first provider that can; the last provider is always tried.

    Same `generate` contract as a single client: a RuntimeError when no provider could answer.
    """

    def __init__(self, providers: list[tuple[str, ModelClient]]) -> None:
        if not providers:
            raise ValueError("A model chain needs at least one provider")
        self._providers = [_Provider(name, client) for name, client in providers]
        self._lock = threading.Lock()

    @property
    def names(self) -> list[str]:
        return [p.name for p in self._providers]

    def warm_up(self) -> None:
        """Load the first provider's model now, if it is a local one.

        A local fallback stays unloaded until it is needed: kept in memory next to the
        retrieval models (2.2 GB for llama3.2:3b), it ran a 16 GB machine out of memory.
        """
        warm = getattr(self._providers[0].client, "warm_up", None)
        if warm is not None:
            warm()

    def generate(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        timeout: float | None = None,
        stop: list[str] | None = None,
    ) -> str:
        failures: list[str] = []
        last = len(self._providers) - 1
        for index, provider in enumerate(self._providers):
            if index < last and not self._available(provider, messages, system_prompt):
                continue
            start = time.perf_counter()
            try:
                answer = provider.client.generate(
                    messages, system_prompt=system_prompt, timeout=timeout, stop=stop
                )
            except QueryCancelledError, ModelBusyError:
                raise  # the user stopped it / the local models are busy: not a provider failure
            except Exception as exc:  # noqa: BLE001 - any provider failure moves to the next one
                METRICS.observe_model_call(provider.name, "failed", time.perf_counter() - start)
                pause = exc.pause_s if isinstance(exc, ProviderError) else _OUTAGE_PAUSE_S
                if index < last:
                    with self._lock:
                        provider.paused_until = time.monotonic() + pause
                    logger.warning(
                        "%s failed (%s); next provider, %s skipped for %.0f s",
                        provider.name,
                        exc,
                        provider.name,
                        pause,
                    )
                failures.append(f"{provider.name}: {exc}")
                continue
            METRICS.observe_model_call(provider.name, "answered", time.perf_counter() - start)
            answered = MODEL_PROVIDERS.get()
            if answered is not None:
                answered.append(provider.name)
            return answer
        raise RuntimeError("No model provider could answer: " + "; ".join(failures))

    def _available(
        self, provider: _Provider, messages: list[dict[str, str]], system_prompt: str | None
    ) -> bool:
        """False while the provider is paused, or when this call would exceed its token budget."""
        with self._lock:
            if time.monotonic() < provider.paused_until:
                return False
        fits = getattr(provider.client, "fits_budget", None)
        if fits is None:
            return True
        prompt = [{"role": "system", "content": system_prompt or ""}, *messages]
        if fits(prompt):
            return True
        METRICS.observe_model_call(provider.name, "skipped_budget")
        return False
