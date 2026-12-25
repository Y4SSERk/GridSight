"""LLM ModelClient abstraction (Ollama) and per-query model-call budget."""

from __future__ import annotations

import json
import logging
import re
import time
import urllib.error
import urllib.request
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Protocol

from gridsight.config import Settings, get_settings
from gridsight.inference import QueryCancelledError, raise_if_cancelled

if TYPE_CHECKING:
    from collections.abc import Callable

# Reasoning models (e.g. Qwen3) may emit hidden reasoning; it must never reach the user.
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN = re.compile(r"<think>", re.IGNORECASE)

logger = logging.getLogger(__name__)

# Upper bound for the per-call context window (llama3.2 supports far more; RAM is the limit).
_MAX_NUM_CTX = 16384

# Receives the text of each generation as the model writes it: ("draft", "") when a new
# attempt starts (a citation repair restarts the draft), then ("token", text) per piece.
# The workflow also reports each step it starts as ("stage", label), for progress displays.
# Streamed text is an UNVERIFIED draft: the verified answer is the workflow's final response.
TOKEN_SINK: ContextVar[Callable[[str, str], None] | None] = ContextVar(
    "gridsight_token_sink", default=None
)


def visible_text(raw: str) -> str:
    """Text safe to show while streaming: closed and still-open <think> blocks removed."""
    text = _THINK_BLOCK.sub("", raw)
    unclosed = _THINK_OPEN.search(text)
    return text[: unclosed.start()] if unclosed else text


class ModelClient(Protocol):
    """Protocol for LLM generation clients."""

    def generate(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        timeout: float | None = None,
        stop: list[str] | None = None,
    ) -> str:
        """Generate a completion; `timeout` bounds the call to the query's remaining budget.

        Generation ends before any string of `stop` would be written.
        """
        ...


class BudgetTracker:
    """Tracks and enforces model call budgets and query timeout constraints."""

    def __init__(self, max_calls: int = 2) -> None:
        self.max_calls = max_calls
        self.current_calls = 0

    def increment(self) -> None:
        """Record a model call, raising RuntimeError if budget is exhausted."""
        if self.current_calls >= self.max_calls:
            raise RuntimeError(
                f"Query budget exhausted: maximum model calls ({self.max_calls}) reached."
            )
        self.current_calls += 1

    @property
    def remaining(self) -> int:
        """Number of remaining model calls allowed."""
        return max(0, self.max_calls - self.current_calls)


class OllamaModelClient:
    """Client for a local Ollama runtime.

    Verifies connectivity and model availability eagerly at construction time so
    failures surface before the first user query rather than mid-pipeline.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2",
        connect_timeout: int = 10,
        generate_timeout: int = 300,
        keep_alive: str = "30m",
        num_ctx: int = 2048,
        num_predict: int = 384,
        num_thread: int = 0,
    ) -> None:
        if not base_url.startswith(("http://", "https://")):
            raise ValueError(f"Ollama URL must be http:// or https://, got {base_url!r}")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.keep_alive = keep_alive
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.num_thread = num_thread
        self.connect_timeout = connect_timeout
        self.generate_timeout = generate_timeout
        # Fail fast: verify Ollama is reachable and the requested model is available.
        self._verify_connectivity()

    def _verify_connectivity(self) -> None:
        """Raise RuntimeError if Ollama is unreachable or the model is not available."""
        tags_url = f"{self.base_url}/api/tags"
        try:
            req = urllib.request.Request(tags_url, method="GET")  # noqa: S310 - http(s) URL, checked in __init__
            # B310/S310: the URL is checked to be http(s) (Settings / OllamaModelClient).
            with urllib.request.urlopen(req, timeout=self.connect_timeout) as resp:  # noqa: S310  # nosec B310
                body: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Cannot reach Ollama at {self.base_url}: {exc}. "
                "Ensure Ollama is running (`ollama serve`) and OLLAMA_BASE_URL is correct."
            ) from exc
        except Exception as exc:
            raise RuntimeError(f"Unexpected error contacting Ollama at {tags_url}: {exc}") from exc
        # /api/tags returns {"models": [{"name": "llama3.2:latest", ...}, ...]}
        available: list[str] = [
            m.get("name", "") for m in body.get("models", []) if isinstance(m, dict)
        ]

        if self.model in available:
            return

        # Ollama appends ":latest" if no tag is specified; compare names without their tag.
        def _base(name: str) -> str:
            return name.split(":")[0].lower()

        match = next((a for a in available if _base(a) == _base(self.model)), None)
        if match is None:
            raise RuntimeError(
                f"Ollama model '{self.model}' is not available at {self.base_url}. "
                f"Available models: {', '.join(available) or '(none)'}. "
                f"Pull it first: `ollama pull {self.model}`"
            )
        self.model = match

    def _chat_request(self, payload: dict[str, Any]) -> urllib.request.Request:
        """A POST to Ollama's /api/chat."""
        return urllib.request.Request(  # noqa: S310 - http(s) URL, checked in __init__
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

    def warm_up(self) -> None:
        """Ask Ollama to load the model now (a chat call with no messages only loads it)."""
        payload = {
            "model": self.model,
            "messages": [],
            "keep_alive": self.keep_alive,
            "options": {"num_ctx": self.num_ctx, **self._thread_option()},
        }
        req = self._chat_request(payload)
        # B310/S310: the URL is checked to be http(s) (Settings / OllamaModelClient).
        with urllib.request.urlopen(req, timeout=self.generate_timeout) as resp:  # noqa: S310  # nosec B310
            resp.read()

    def generate(
        self,
        messages: list[dict[str, str]],
        system_prompt: str | None = None,
        timeout: float | None = None,
        stop: list[str] | None = None,
    ) -> str:
        """Call Ollama /api/chat, bounded by the remaining query budget.

        When a TOKEN_SINK is set for this request, the reply is streamed to it as it is
        written; the return value (the full reply) is the same either way.
        """
        formatted_messages: list[dict[str, str]] = []
        if system_prompt:
            formatted_messages.append({"role": "system", "content": system_prompt})
        formatted_messages.extend(messages)
        sink = TOKEN_SINK.get()
        num_ctx = self.context_for(formatted_messages)

        payload = {
            "model": self.model,
            "messages": formatted_messages,
            "stream": sink is not None,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": {
                "num_ctx": num_ctx,
                "num_predict": self.num_predict,
                "temperature": 0.2,
                **self._thread_option(),
                **({"stop": stop} if stop else {}),
            },
        }

        req = self._chat_request(payload)
        effective = max(
            1.0, min(self.generate_timeout, timeout) if timeout else self.generate_timeout
        )
        try:
            # B310/S310: the URL is checked to be http(s) (Settings / OllamaModelClient).
            with urllib.request.urlopen(req, timeout=effective) as resp:  # noqa: S310  # nosec B310
                if sink is None:
                    result: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
                    content = str(result.get("message", {}).get("content", ""))
                else:
                    content, result = self._read_stream(resp, sink, time.monotonic() + effective)
        except QueryCancelledError:
            raise  # the user stopped the request: not a model failure
        except Exception as e:
            raise RuntimeError(f"Ollama generation failed at {req.full_url}: {e}") from e
        self._log_usage(result, num_ctx)
        return _THINK_BLOCK.sub("", content).strip()

    def _thread_option(self) -> dict[str, int]:
        """Ollama's `num_thread` option, when configured."""
        # Sent identically in every call, warm-up included: Ollama reloads the model when its
        # runner options change.
        return {"num_thread": self.num_thread} if self.num_thread > 0 else {}

    def context_for(self, messages: list[dict[str, str]]) -> int:
        """Smallest context window (configured size, doubled as needed) that fits the call.

        A small window saves memory, but Ollama silently cuts the START of a prompt that does
        not fit, which is where the instructions are. Prompts estimated too large (at a
        conservative 3 characters per token, plus the answer) get a larger window for that
        call; Ollama reloads the model for it, which is rare and costs a few seconds.
        """
        needed = sum(len(m.get("content", "")) for m in messages) // 3 + self.num_predict + 64
        ctx = self.num_ctx
        while ctx < needed and ctx < _MAX_NUM_CTX:
            ctx *= 2
        if ctx != self.num_ctx:
            logger.info("Large prompt (~%d tokens): context window %d for this call", needed, ctx)
        return ctx

    @staticmethod
    def _read_stream(
        resp: Any, sink: Callable[[str, str], None], deadline: float
    ) -> tuple[str, dict[str, Any]]:
        """Read Ollama's NDJSON stream, forwarding visible text; returns (reply, final chunk).

        The socket timeout only bounds each read, so the overall deadline is checked per chunk.
        """
        sink("draft", "")
        parts: list[str] = []
        shown = ""
        last: dict[str, Any] = {}
        for line in resp:
            raise_if_cancelled()  # leaving the loop closes the connection: Ollama stops writing
            if time.monotonic() > deadline:
                raise TimeoutError("generation exceeded the query deadline")
            if not line.strip():
                continue
            last = json.loads(line)
            if last.get("error"):
                raise RuntimeError(str(last["error"]))
            parts.append(str(last.get("message", {}).get("content", "")))
            visible = visible_text("".join(parts))
            if visible.startswith(shown) and len(visible) > len(shown):
                sink("token", visible[len(shown) :])
                shown = visible
            if last.get("done"):
                break
        return "".join(parts), last

    def _log_usage(self, result: dict[str, Any], num_ctx: int) -> None:
        """Log prompt size and timings; warn when the prompt filled the context window."""
        prompt_tokens = int(result.get("prompt_eval_count") or 0)
        logger.info(
            "ollama call: prompt_tokens=%d output_tokens=%d load_s=%.1f total_s=%.1f",
            prompt_tokens,
            int(result.get("eval_count") or 0),
            int(result.get("load_duration") or 0) / 1e9,
            int(result.get("total_duration") or 0) / 1e9,
        )
        if prompt_tokens >= num_ctx:
            logger.warning(
                "Prompt reached the context window (%d tokens): Ollama truncated it. "
                "Raise OLLAMA_NUM_CTX.",
                num_ctx,
            )


def get_model_client(settings: Settings | None = None) -> ModelClient:
    """The configured generation chain (LLM_CHAIN), e.g. groq then the local Ollama model.

    Ollama's connectivity and model availability are verified at construction: a missing model
    or an unreachable server raises RuntimeError immediately, never a silent substitute. A cloud
    provider listed without its API key is left out, with a warning.
    """
    from gridsight.orchestration.model_chain import ModelChain, OpenAICompatibleClient

    cfg = settings or get_settings()
    cloud = {
        "groq": (cfg.groq_base_url, cfg.groq_api_key, cfg.groq_model),
    }
    providers: list[tuple[str, ModelClient]] = []
    for name in cfg.llm_providers:
        if name == "ollama":
            providers.append(
                (
                    "ollama",
                    OllamaModelClient(
                        base_url=cfg.ollama_base_url,
                        model=cfg.ollama_model,
                        keep_alive=cfg.ollama_keep_alive,
                        num_ctx=cfg.ollama_num_ctx,
                        num_predict=cfg.ollama_num_predict,
                        num_thread=cfg.ollama_num_thread,
                    ),
                )
            )
            continue
        base_url, api_key, model = cloud[name]
        if not api_key:
            logger.warning(
                "LLM_CHAIN lists %s but %s_API_KEY is empty: skipped", name, name.upper()
            )
            continue
        providers.append(
            (
                name,
                OpenAICompatibleClient(
                    name,
                    base_url,
                    api_key,
                    model,
                    max_completion_tokens=cfg.cloud_max_completion_tokens,
                    reasoning_effort=cfg.cloud_reasoning_effort,
                    request_timeout=cfg.cloud_timeout_seconds,
                ),
            )
        )
    if not providers:
        raise RuntimeError(
            f"No usable model provider in LLM_CHAIN={cfg.llm_chain!r}: set the API keys of "
            "its cloud providers, or add ollama."
        )
    logger.info("Generation chain: %s", " -> ".join(name for name, _ in providers))
    return ModelChain(providers)
