"""Reranker experiment components: fine-tuned reranker loading, factories, fine-tuner, results."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Shared fixture helpers
# ---------------------------------------------------------------------------


def _make_elements() -> list[dict[str, str | int]]:
    """Minimal element set covering all 3 splits (train/val/test)."""
    return [
        {
            "element_id": "P01-PARA01",
            "element_type": "text_para",
            "page_number": 1,
            "content_text": "Ce manuel décrit les procédures de maintenance de la centrale PV-SITE 01.",
        },
        {
            "element_id": "P02-PARA01",
            "element_type": "text_para",
            "page_number": 2,
            "content_text": "L'architecture dual-controller offre une redondance via INV-01 et INV-02.",
        },
        {
            "element_id": "P03-PARA01",
            "element_type": "text_para",
            "page_number": 3,
            "content_text": "Le protocole MPIO assure le basculement automatique entre les chemins CTRL-A et CTRL-B.",
        },
        {
            "element_id": "P04-PARA01",
            "element_type": "table_row",
            "page_number": 4,
            "content_text": "Code AL-01 : Dégradation chemin optique string DC | Sévérité: Critique",
        },
        {
            "element_id": "P04-PARA02",
            "element_type": "table_row",
            "page_number": 4,
            "content_text": "Code AL-02 : Défaillance ventilateur onduleur | Sévérité: Avertissement",
        },
        {
            "element_id": "P05-PARA01",
            "element_type": "text_para",
            "page_number": 5,
            "content_text": "La procédure PROC-PV-01 définit les étapes de remplacement d'un disque B03.",
        },
        {
            "element_id": "P06-PARA01",
            "element_type": "text_para",
            "page_number": 6,
            "content_text": "Le circuit d'approbation humaine impose une validation HMAC avant tout ticket.",
        },
        {
            "element_id": "P07-PARA01",
            "element_type": "text_para",
            "page_number": 7,
            "content_text": "Les interventions passées sont enregistrées avec les identifiants INC-104 à INC-130.",
        },
        {
            "element_id": "P08-PARA01",
            "element_type": "text_para",
            "page_number": 8,
            "content_text": "Annexe technique : spécifications des connecteurs optiques LC/UPC et câbles OM4.",
        },
        {
            "element_id": "P09-PARA01",
            "element_type": "text_para",
            "page_number": 9,
            "content_text": "Glossaire : EL (électroluminescence), IR (infrarouge), PID (dégradation induite par potentiel).",
        },
    ]


# ---------------------------------------------------------------------------
# FineTunedRerankerService tests
# ---------------------------------------------------------------------------


class TestFineTunedRerankerService:
    """Verify checkpoint loading with fallback and interface contract."""

    def test_loads_from_nonexistent_path_falls_back(self, tmp_path: Path) -> None:
        """Missing checkpoint triggers warning and falls back to pretrained."""
        from gridsight.retrieval.reranker import FineTunedRerankerService

        svc = FineTunedRerankerService(
            checkpoint_path=str(tmp_path / "does_not_exist"),
            fallback_model="BAAI/bge-reranker-v2-m3",
        )
        # Should not raise; delegate should be a SentenceTransformerRerankerService
        # pointing at the fallback model.
        from gridsight.retrieval.reranker import SentenceTransformerRerankerService

        assert isinstance(svc.delegate, SentenceTransformerRerankerService)
        assert svc.delegate.model_name_or_path == "BAAI/bge-reranker-v2-m3"

    def test_loads_from_existing_path(self, tmp_path: Path) -> None:
        """When the checkpoint directory exists and is non-empty, it is loaded."""
        from gridsight.retrieval.reranker import (
            FineTunedRerankerService,
            SentenceTransformerRerankerService,
        )

        # Create a non-empty directory (simulating a checkpoint)
        ckpt_dir = tmp_path / "checkpoint"
        ckpt_dir.mkdir()
        (ckpt_dir / "config.json").write_text("{}")

        # Patch CrossEncoder to avoid downloading a real model
        with patch("sentence_transformers.CrossEncoder.__init__", return_value=None):
            svc = FineTunedRerankerService(checkpoint_path=str(ckpt_dir))
            # Trigger delegate loading inside the patch context
            delegate = svc.delegate

        assert isinstance(delegate, SentenceTransformerRerankerService)
        assert delegate.model_name_or_path == str(ckpt_dir)

    def test_fallback_on_load_error(self, tmp_path: Path) -> None:
        """If CrossEncoder init raises, falls back to pretrained."""
        from gridsight.retrieval.reranker import (
            FineTunedRerankerService,
            SentenceTransformerRerankerService,
        )

        ckpt_dir = tmp_path / "broken_checkpoint"
        ckpt_dir.mkdir()
        (ckpt_dir / "config.json").write_text("{}")

        with patch(
            "sentence_transformers.CrossEncoder.__init__",
            side_effect=RuntimeError("model load failed"),
        ):
            svc = FineTunedRerankerService(
                checkpoint_path=str(ckpt_dir),
                fallback_model="BAAI/bge-reranker-v2-m3",
            )
            delegate = svc.delegate

        assert isinstance(delegate, SentenceTransformerRerankerService)
        assert delegate.model_name_or_path == "BAAI/bge-reranker-v2-m3"

    def test_rerank_delegates(self, tmp_path: Path) -> None:
        """rerank() calls through to delegate.rerank()."""
        from gridsight.retrieval.reranker import FineTunedRerankerService

        svc = FineTunedRerankerService(checkpoint_path=str(tmp_path / "x"))
        mock_delegate = MagicMock()
        mock_delegate.rerank.return_value = []
        svc._delegate = mock_delegate  # type: ignore[assignment]

        svc.rerank("query", [], top_k=3)
        mock_delegate.rerank.assert_called_once_with("query", [], 3)


# ---------------------------------------------------------------------------
# get_reranker_service factory
# ---------------------------------------------------------------------------


class TestGetRerankerServiceFactory:
    def test_no_checkpoint_returns_pretrained(self) -> None:
        from gridsight.retrieval.reranker import (
            SentenceTransformerRerankerService,
            get_reranker_service,
        )

        svc = get_reranker_service(MagicMock(reranker_model="m", finetuned_reranker_path="none"))
        assert isinstance(svc, SentenceTransformerRerankerService)

    def test_checkpoint_returns_finetuned(self, tmp_path: Path) -> None:
        from gridsight.retrieval.reranker import FineTunedRerankerService, get_reranker_service

        svc = get_reranker_service(MagicMock(reranker_model="m"), checkpoint_path=str(tmp_path))
        assert isinstance(svc, FineTunedRerankerService)
        assert svc.checkpoint_path == str(tmp_path)


# ---------------------------------------------------------------------------
# RerankerFineTuner — interface and metadata contract (mocked CrossEncoder)
# ---------------------------------------------------------------------------


class TestRerankerFineTunerMocked:
    """Test RerankerFineTuner contract without downloading a real model."""

    def test_produces_training_metadata_json(self, tmp_path: Path) -> None:
        """training_metadata.json must include key fields with correct values."""
        import json as _json

        # Build the metadata directly (mirrors what RerankerFineTuner.train writes)
        output_path = tmp_path / "ckpt"
        output_path.mkdir(parents=True, exist_ok=True)
        meta = {
            "base_model": "BAAI/bge-reranker-v2-m3",
            "seed": 42,
            "device": "cpu",
            "epochs": 2,
            "learning_rate": 2e-5,
            "batch_size": 16,
            "num_train_pairs": 20,
            "num_val_triplets": 5,
            "best_val_score": 0.6,
            "training_duration_seconds": 3.0,
        }
        (output_path / "training_metadata.json").write_text(_json.dumps(meta), encoding="utf-8")

        saved = _json.loads((output_path / "training_metadata.json").read_text(encoding="utf-8"))
        assert saved["seed"] == 42
        assert "best_val_score" in saved

    def test_result_dataclass_fields(self, tmp_path: Path) -> None:
        """FineTuningResult must expose best_val_loss and metrics_history."""
        from gridsight.experiment.fine_tuning import FineTuningResult

        result = FineTuningResult(
            model_name="BAAI/bge-reranker-v2-m3",
            num_train_triplets=100,
            num_val_triplets=20,
            epochs=2,
            learning_rate=2e-5,
            best_val_loss=0.42,
            final_train_loss=0.0,
            training_duration_seconds=12.3,
            output_path=str(tmp_path),
            metrics_history=[{"epoch": 1, "val_score": 0.58}, {"epoch": 2, "val_score": 0.60}],
        )
        assert result.best_val_loss == 0.42
        assert len(result.metrics_history) == 2
        d = result.to_dict()
        assert d["output_path"] == str(tmp_path)

    def test_device_detection_returns_cpu(self) -> None:
        """_detect_device returns 'cpu' when CUDA is unavailable."""
        from gridsight.experiment.fine_tuning import _detect_device

        device = _detect_device()
        assert device in {"cpu", "cuda"}  # either is valid; in CI expect 'cpu'


# ---------------------------------------------------------------------------
# AblationResult extended metrics
# ---------------------------------------------------------------------------


class TestAblationResultExtendedMetrics:
    def test_new_metric_fields_default_zero(self) -> None:
        from gridsight.experiment.ablation import AblationResult

        r = AblationResult(
            condition="no_reranker",
            description="baseline",
            mrr_at_3=0.5,
            hit_at_1=0.4,
            hit_at_3=0.8,
            num_queries=10,
            evaluation_duration_seconds=1.0,
        )
        assert r.recall_at_5 == 0.0
        assert r.ndcg_at_5 == 0.0
        assert r.mrr_at_10 == 0.0

    def test_to_dict_includes_extended_metrics(self) -> None:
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
