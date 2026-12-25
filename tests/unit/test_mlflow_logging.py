"""What GridSight writes to MLflow, on a local file-backed store (no tracking server)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from gridsight.config import Settings
from gridsight.evaluation.harness import CaseResult, EvaluationReport, _log_mlflow
from gridsight.experiment.tracking import log_adapter_report

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

mlflow = pytest.importorskip("mlflow")
pytestmark = pytest.mark.unit


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    monkeypatch.chdir(tmp_path)  # artifacts of a local store go under the working directory
    previous = mlflow.get_tracking_uri()
    yield f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(previous)


def _only_run(experiment: str) -> Any:
    runs = mlflow.search_runs(experiment_names=[experiment], output_format="list")
    assert len(runs) == 1
    return runs[0]


def test_evaluation_run_holds_the_models_the_scores_and_one_row_per_case(store: str) -> None:
    report = EvaluationReport(
        dataset="d",
        models="m",
        results=[
            CaseResult("R-1", "retrieval", "el", True, metrics={"recall_at_5": 1.0}),
            CaseResult("R-2", "retrieval", "el", False, metrics={"recall_at_5": 0.0}, reason="x"),
            CaseResult("G-1", "guard", "command", True),
        ],
        duration_seconds=1.5,
    )
    settings = Settings(
        mlflow_tracking_uri=store, reranker_model="org/base", finetuned_reranker_path="none"
    )

    _log_mlflow(report, settings, end_to_end=False)

    run = _only_run("gridsight-evaluation")
    assert run.data.params["reranker"] == "org/base"
    assert run.data.params["llm_chain"] == "none"  # no answer was generated
    assert run.data.metrics["recall_at_5"] == 0.5
    assert "answer_exactness" not in run.data.metrics  # not measured: absent, not 0
    table = json.loads(mlflow.artifacts.load_text(f"runs:/{run.info.run_id}/cases.json"))
    rows = [dict(zip(table["columns"], row, strict=True)) for row in table["data"]]
    assert [r["id"] for r in rows] == ["R-1", "R-2", "G-1"]
    assert rows[2]["recall_at_5"] is None


def test_adapter_report_becomes_curves_and_test_scores(store: str) -> None:
    report = {
        "method": "lora",
        "finished_at": "2026-01-02T03:04:05+00:00",
        "base_model": "org/base",
        "base_revision": "abc",
        "dataset_sha256": "0" * 64,
        "training": {
            "device_name": "gpu",
            "trainable_parameters": 10,
            "train_groups_used": 5,
            "best_epoch": 1,
            "baseline_val": {"ndcg_at_5": 0.4, "ood_groups": 3},
            "history": [{"epoch": 1, "train_loss": 0.8, "ndcg_at_5": 0.6}],
        },
        "test_questions": 7,
        "ablation": {"finetuned_reranker": {"ndcg_at_5": 0.61, "description": "text"}},
        "promoted": True,
        "decision": "promoted",
    }

    run_id = log_adapter_report(report, store)

    run = _only_run("gridsight-reranker-finetuning")
    assert run.info.run_id == run_id
    assert run.data.metrics["test_finetuned_reranker_ndcg_at_5"] == 0.61
    curve = mlflow.MlflowClient().get_metric_history(run_id, "val_ndcg_at_5")
    assert [(m.step, m.value) for m in curve] == [(0, 0.4), (1, 0.6)]
