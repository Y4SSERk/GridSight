"""UI supervision health: the API's dependency checks plus the optional MLflow probe.

Each component is reported independently: one failure never hides the state of the others.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from gridsight.ui.api_client import ApiError
from gridsight.ui.common import check_services_health


def _api(checks: dict[str, bool] | None = None, reachable: bool = True) -> MagicMock:
    api = MagicMock()
    if reachable:
        api.health.return_value = {"status": "ok", "checks": checks or {}}
    else:
        api.health.side_effect = ApiError(0, "connection refused")
    return api


def _health(api: MagicMock, mlflow_up: bool = True) -> dict[str, bool]:
    with patch("gridsight.experiment.tracking.mlflow_is_running", return_value=mlflow_up):
        return check_services_health(api, "http://localhost:5000")


def test_all_components_healthy() -> None:
    health = _health(_api({"postgres": True, "qdrant": True, "minio": True}))
    assert health == {"api": True, "postgres": True, "qdrant": True, "minio": True, "mlflow": True}


def test_each_store_failure_is_isolated() -> None:
    for down in ("postgres", "qdrant", "minio"):
        checks = {name: name != down for name in ("postgres", "qdrant", "minio")}
        health = _health(_api(checks))
        assert health[down] is False
        assert all(health[n] for n in ("api", "postgres", "qdrant", "minio") if n != down)


def test_mlflow_is_optional_and_independent() -> None:
    health = _health(_api({"postgres": True, "qdrant": True, "minio": True}), mlflow_up=False)
    assert health["mlflow"] is False
    assert health["api"] and health["postgres"] and health["qdrant"] and health["minio"]


def test_unreachable_api_marks_the_stores_unknown_but_still_probes_mlflow() -> None:
    health = _health(_api(reachable=False), mlflow_up=True)
    assert health == {
        "api": False,
        "postgres": False,
        "qdrant": False,
        "minio": False,
        "mlflow": True,
    }
