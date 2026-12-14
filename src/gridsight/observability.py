"""Structured logging and in-process Prometheus metrics (no external dependency)."""

from __future__ import annotations

import json
import logging
import threading
from collections import defaultdict

_RESERVED = set(vars(logging.makeLogRecord({})))


class JsonFormatter(logging.Formatter):
    """One JSON object per line, including any `extra=` fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        payload |= {k: v for k, v in vars(record).items() if k not in _RESERVED}
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(level: str = "INFO", as_json: bool = False) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(
        JsonFormatter()
        if as_json
        else logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())


_BUCKETS = (0.1, 0.5, 1, 2, 5, 10, 30, 60, 120)


class Metrics:
    """Thread-safe counters and latency histograms rendered in Prometheus text format."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = defaultdict(float)
        self._hist: dict[tuple[str, tuple[tuple[str, str], ...]], list[float]] = {}

    def _inc(self, name: str, labels: dict[str, str], value: float = 1.0) -> None:
        self._counters[(name, tuple(sorted(labels.items())))] += value

    def _observe(self, name: str, labels: dict[str, str], seconds: float) -> None:
        key = (name, tuple(sorted(labels.items())))
        # layout: one count per bucket, then +Inf count, then sum
        h = self._hist.setdefault(key, [0.0] * (len(_BUCKETS) + 2))
        for i, b in enumerate(_BUCKETS):
            if seconds <= b:
                h[i] += 1
        h[-2] += 1
        h[-1] += seconds

    def observe_request(self, method: str, path: str, status: int, seconds: float) -> None:
        with self._lock:
            labels = {"method": method, "path": path, "status": str(status)}
            self._inc("gridsight_http_requests_total", labels)
            self._observe("gridsight_http_request_seconds", {"path": path}, seconds)

    def observe_query(self, intent: str, seconds: float, citations_valid: bool | None) -> None:
        with self._lock:
            self._inc("gridsight_queries_total", {"intent": intent})
            self._observe("gridsight_query_seconds", {"intent": intent}, seconds)
            if citations_valid is not None:
                self._inc(
                    "gridsight_citation_checks_total",
                    {"valid": str(citations_valid).lower()},
                )

    def observe_model_call(self, provider: str, outcome: str, seconds: float | None = None) -> None:
        """One generation attempt: outcome is answered, failed or skipped_budget."""
        with self._lock:
            self._inc("gridsight_model_calls_total", {"provider": provider, "outcome": outcome})
            if seconds is not None:
                self._observe("gridsight_model_call_seconds", {"provider": provider}, seconds)

    def render(self) -> str:
        def fmt(labels: tuple[tuple[str, str], ...], extra: str = "") -> str:
            parts = [f'{k}="{v}"' for k, v in labels]
            if extra:
                parts.append(extra)
            return "{" + ",".join(parts) + "}" if parts else ""

        lines: list[str] = []
        with self._lock:
            for (name, labels), value in sorted(self._counters.items()):
                lines.append(f"{name}{fmt(labels)} {value:g}")
            for (name, labels), h in sorted(self._hist.items()):
                for i, b in enumerate(_BUCKETS):
                    lines.append(f"{name}_bucket{fmt(labels, f'le="{b}"')} {h[i]:g}")
                lines.append(f"{name}_bucket{fmt(labels, 'le="+Inf"')} {h[-2]:g}")
                lines.append(f"{name}_count{fmt(labels)} {h[-2]:g}")
                lines.append(f"{name}_sum{fmt(labels)} {h[-1]:.6f}")
        return "\n".join(lines) + "\n"


METRICS = Metrics()
