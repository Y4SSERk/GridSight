"""Reranker experiment components: reranker factory and result records."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit


def test_reranker_factory_returns_the_configured_model() -> None:
    from gridsight.retrieval.reranker import (
        SentenceTransformerRerankerService,
        get_reranker_service,
    )

    svc = get_reranker_service(MagicMock(reranker_model="m"))
    assert isinstance(svc, SentenceTransformerRerankerService)
    assert svc.model_name_or_path == "m"


def test_fine_tuning_result_serialises_every_field(tmp_path: Path) -> None:
    from gridsight.experiment.fine_tuning import FineTuningResult

    result = FineTuningResult(
        model_name="BAAI/bge-reranker-v2-m3",
        num_train_triplets=100,
        num_val_triplets=20,
        epochs=2,
        learning_rate=2e-5,
        best_val_score=None,
        training_duration_seconds=12.3,
        output_path=str(tmp_path),
        metrics_history=[{"epoch": 1, "val_score": 0.58}, {"epoch": 2, "val_score": 0.60}],
    )
    d = result.to_dict()
    assert d["output_path"] == str(tmp_path)
    assert d["best_val_score"] is None
    assert len(d["metrics_history"]) == 2


def test_ablation_result_serialises_extended_metrics() -> None:
    from gridsight.experiment.ablation import AblationResult

    r = AblationResult(
        condition="finetuned_reranker",
        description="fine-tuned",
        mrr_at_3=0.6,
        hit_at_1=0.5,
        hit_at_3=0.9,
        num_queries=15,
        evaluation_duration_seconds=2.3,
        recall_at_5=0.87,
        ndcg_at_5=0.72,
        mrr_at_10=0.63,
    )
    d = r.to_dict()
    assert d["recall_at_5"] == 0.87
    assert d["ndcg_at_5"] == 0.72
    assert d["mrr_at_10"] == 0.63
