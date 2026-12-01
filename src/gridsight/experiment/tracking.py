"""MLflow is optional and started on demand: check it is running before logging to it."""

from __future__ import annotations

import urllib.request

MLFLOW_START_COMMAND = (
    "docker compose --env-file .env -f docker/docker-compose.yml --profile experiment up -d mlflow"
)


def mlflow_is_running(tracking_uri: str, timeout: float = 2.0) -> bool:
    """True when the MLflow tracking server answers its health endpoint."""
    try:
        with urllib.request.urlopen(f"{tracking_uri.rstrip('/')}/health", timeout=timeout) as r:
            return bool(r.status == 200)
    except Exception:
        return False


def require_mlflow(tracking_uri: str) -> None:
    """Fail fast (before any long run) when MLflow logging is requested but MLflow is down."""
    if not mlflow_is_running(tracking_uri):
        raise RuntimeError(
            f"MLflow is not running at {tracking_uri}. It starts only on demand: "
            f"{MLFLOW_START_COMMAND}"
        )
