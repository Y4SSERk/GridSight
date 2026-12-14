"""Reranker experiment failure modes: empty datasets, seeds, bad models, MLflow errors."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from gridsight.experiment.ablation import AblationRunner
from gridsight.experiment.fine_tuning import RerankerFineTuner
from gridsight.experiment.triplet_generator import TripletDataset, TripletGenerator
from gridsight.retrieval.reranker import NoOpRerankerService

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# 1. NoOpRerankerService (pure RRF baseline verification)
# ---------------------------------------------------------------------------


class TestNoOpRerankerService:
    def test_preserves_order_and_truncates(self) -> None:
        """NoOpRerankerService returns elements in exact input order sliced to top_k."""
        import uuid

        from gridsight.domain.models import ElementType, MatchType, RetrievedElement

        dummy_rev_id = uuid.uuid4()
        candidates = [
            RetrievedElement(
                element_id=f"EL-{i}",
                revision_id=dummy_rev_id,
                document_id="PV-DOC-001",
                page_number=i,
                content_text=f"Content {i}",
                element_type=ElementType.TEXT_PARA,
                score=1.0 / (i + 1),
                match_type=MatchType.FTS,
                content_hash_sha256=f"hash_{i}",
            )
            for i in range(10)
        ]

        reranker = NoOpRerankerService()

        result = reranker.rerank("any query", candidates, top_k=3)
        assert len(result) == 3
        assert [r.element_id for r in result] == ["EL-0", "EL-1", "EL-2"]

    def test_empty_candidates_returns_empty(self) -> None:
        reranker = NoOpRerankerService()
        assert reranker.rerank("query", [], top_k=5) == []


# ---------------------------------------------------------------------------
# 2. Empty evaluation dataset handling
# ---------------------------------------------------------------------------


class TestEmptyEvaluationDataset:
    def test_ablation_empty_dataset(self) -> None:
        empty_ds = TripletDataset(train=[], val=[], test=[])
        report = AblationRunner().run(empty_ds)
        assert "error" in report.metadata
        assert len(report.results) == 0


# ---------------------------------------------------------------------------
# 3. Deterministic seed behavior
# ---------------------------------------------------------------------------


class TestDeterministicSeedBehavior:
    def test_triplet_generator_determinism(self) -> None:
        elements = [
            {
                "element_id": f"E{i}",
                "page_number": (i % 9) + 1,
                "content_text": f"Test text long enough for element {i}.",
            }
            for i in range(20)
        ]
        g1 = TripletGenerator(seed=123)
        g2 = TripletGenerator(seed=123)
        ds1 = g1.generate(elements, triplets_per_element=2)
        ds2 = g2.generate(elements, triplets_per_element=2)
        assert ds1.total == ds2.total
        for t1, t2 in zip(ds1.train, ds2.train, strict=False):
            assert t1.query == t2.query
            assert t1.positive_element_id == t2.positive_element_id
            assert t1.negative_element_id == t2.negative_element_id


# ---------------------------------------------------------------------------
# 4. Invalid model configuration
# ---------------------------------------------------------------------------


class TestInvalidModelConfiguration:
    def test_invalid_model_name_raises(self, tmp_path: Path) -> None:
        """Initializing RerankerFineTuner with a non-existent HuggingFace repo should fail on train."""
        tuner = RerankerFineTuner(
            model_name="this-model-definitely-does-not-exist-xyz123456",
            output_dir=str(tmp_path / "out"),
        )
        empty_ds = TripletDataset(train=[], val=[], test=[])
        with pytest.raises((OSError, ValueError, RuntimeError)):  # Model loading failure
            tuner.train(empty_ds, epochs=1)


# ---------------------------------------------------------------------------
# 5. MLflow logging failure behavior
# ---------------------------------------------------------------------------


class TestMLflowLoggingFailure:
    def test_mlflow_unreachable_raises_exception(self) -> None:
        """When MLflow server is completely unreachable, log_experiment must raise, not swallow."""
        import mlflow

        from gridsight.config import Settings
        from gridsight.experiment.ablation import AblationReport, MLflowExperimentLogger

        prev_uri = mlflow.get_tracking_uri()
        bad_settings = Settings(
            mlflow_tracking_uri="http://127.0.0.1:59999",  # unreachable port
            minio_endpoint="127.0.0.1:59999",
        )
        logger = MLflowExperimentLogger(settings=bad_settings)
        empty_ds = TripletDataset(train=[], val=[], test=[])
        report = AblationReport(results=[], best_condition="")

        try:
            with pytest.raises(Exception):  # noqa: B017
                logger.log_experiment(
                    dataset=empty_ds,
                    fine_tuning_result=None,
                    ablation_report=report,
                    experiment_name="test-unreachable",
                )
        finally:
            mlflow.set_tracking_uri(prev_uri)
