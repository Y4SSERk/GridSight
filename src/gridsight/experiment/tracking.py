"""MLflow is optional and started on demand: check it is running before logging to it."""

from __future__ import annotations

import urllib.request
from typing import Any

MLFLOW_START_COMMAND = (
    "docker compose --env-file .env -f docker/docker-compose.yml --profile experiment up -d mlflow"
)


def mlflow_is_running(tracking_uri: str, timeout: float = 2.0) -> bool:
    """True when the MLflow tracking server answers its health endpoint."""
    try:
        url = f"{tracking_uri.rstrip('/')}/health"
        if not url.startswith(("http://", "https://")):
            return False
        # B310/S310: the URL was checked to be http(s) just above.
        with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310  # nosec B310
            return bool(r.status == 200)
    except Exception:  # noqa: BLE001 - any failure means "not running"
        return False


def require_mlflow(tracking_uri: str) -> None:
    """Fail fast (before any long run) when MLflow is requested but its client or server is not."""
    try:
        import mlflow  # noqa: F401 - a broken client must not surface after the run
    except ImportError as exc:
        raise RuntimeError(f"the MLflow client cannot be loaded: {exc}") from exc
    if not mlflow_is_running(tracking_uri):
        raise RuntimeError(
            f"MLflow is not running at {tracking_uri}. It starts only on demand: "
            f"{MLFLOW_START_COMMAND}"
        )


def log_adapter_report(report: dict[str, Any], tracking_uri: str) -> str:
    """Log the report of an imported reranker adapter (training and ablation); return the run id.

    Training happens on Kaggle, out of MLflow's reach: the report written by
    `gridsight import-reranker-adapter` is what brings its curves and scores here.
    """
    import mlflow

    training = report["training"]
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("gridsight-reranker-finetuning")
    with mlflow.start_run(run_name=f"{report['method']} | {report['finished_at'][:10]}") as run:
        mlflow.log_params(
            {
                "method": report["method"],
                "base_model": report["base_model"],
                "base_revision": report["base_revision"],
                "dataset_sha256": report["dataset_sha256"],
                "device": training["device_name"],
                "trainable_parameters": training["trainable_parameters"],
                "train_groups": training["train_groups_used"],
                "best_epoch": training["best_epoch"],
                "test_questions": report["test_questions"],
                "promoted": report["promoted"],
            }
        )
        # Epoch 0 is the untrained model on the same validation questions.
        for scores in ({"epoch": 0, **training["baseline_val"]}, *training["history"]):
            mlflow.log_metrics(
                {
                    f"val_{k}" if k != "train_loss" else k: float(v)
                    for k, v in scores.items()
                    if k in ("train_loss", "ndcg_at_5", "mrr_at_10", "ood_top_score_mean")
                },
                step=int(scores["epoch"]),
            )
        for condition, scores in report["ablation"].items():
            mlflow.log_metrics(
                {
                    f"test_{condition}_{k}": float(scores[k])
                    for k in ("hit_at_1", "recall_at_5", "ndcg_at_5", "mrr_at_10")
                    if k in scores
                }
            )
        mlflow.set_tag("mlflow.note.content", report["decision"])
        mlflow.log_dict(report, "report.json")
        return str(run.info.run_id)
