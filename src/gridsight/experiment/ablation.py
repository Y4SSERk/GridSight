"""3-way retrieval ablation experiment: no reranker vs pretrained vs fine-tuned.

Evaluates retrieval quality on the held-out test split triplets, measuring
MRR@3, Hit@1, and Hit@3, and logs all results to MLflow.
"""

from __future__ import annotations

import json
import logging
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from gridsight.config import Settings, get_settings

if TYPE_CHECKING:
    from collections.abc import Callable

    from gridsight.experiment.triplet_generator import TripletDataset
    from gridsight.retrieval.reranker import RerankerService

logger = logging.getLogger(__name__)


@dataclass
class AblationCondition:
    """Configuration for a single ablation condition."""

    name: str
    description: str
    reranker_enabled: bool


@dataclass
class AblationResult:
    """Evaluation metrics for a single ablation condition."""

    condition: str
    description: str
    mrr_at_3: float
    hit_at_1: float
    hit_at_3: float
    num_queries: int
    evaluation_duration_seconds: float
    # Extended metrics
    recall_at_5: float = 0.0
    ndcg_at_5: float = 0.0
    mrr_at_10: float = 0.0
    # Queries whose search raised: excluded from the metrics above (num_queries counts only the
    # scored ones), so that a backend outage is reported as errors, not as a poor reranker.
    failed_queries: int = 0
    per_query_details: list[dict[str, Any]] = field(default_factory=list)

    def scores(self) -> dict[str, float]:
        """The ranking metrics, or nothing when no query was scored (all searches failed):
        0.0 would read as a real, poor score."""
        if not self.num_queries:
            return {}
        return {
            "mrr_at_3": self.mrr_at_3,
            "hit_at_1": self.hit_at_1,
            "hit_at_3": self.hit_at_3,
            "recall_at_5": self.recall_at_5,
            "ndcg_at_5": self.ndcg_at_5,
            "mrr_at_10": self.mrr_at_10,
        }

    def to_dict(self) -> dict[str, Any]:
        unscored = dict.fromkeys(
            ("mrr_at_3", "hit_at_1", "hit_at_3", "recall_at_5", "ndcg_at_5", "mrr_at_10")
        )
        return {
            "condition": self.condition,
            "description": self.description,
            **(self.scores() or unscored),  # null, not 0.0, when nothing was scored
            "num_queries": self.num_queries,
            "failed_queries": self.failed_queries,
            "evaluation_duration_seconds": self.evaluation_duration_seconds,
        }


@dataclass
class AblationReport:
    """Complete report of the 3-way ablation experiment."""

    results: list[AblationResult] = field(default_factory=list)
    best_condition: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "results": [r.to_dict() for r in self.results],
            "best_condition": self.best_condition,
            "metadata": self.metadata,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)


# The 3 standard ablation conditions
ABLATION_CONDITIONS: list[AblationCondition] = [
    AblationCondition(
        name="no_reranker",
        description="Baseline: RRF fusion only, no cross-encoder reranking",
        reranker_enabled=False,
    ),
    AblationCondition(
        name="pretrained_reranker",
        description="Pretrained BGE-Reranker-v2-m3 (no domain fine-tuning)",
        reranker_enabled=True,
    ),
    AblationCondition(
        name="finetuned_reranker",
        description="BGE-Reranker-v2-m3 fine-tuned on knowledge-base domain triplets",
        reranker_enabled=True,
    ),
]


def _frac(ranks: list[int], pred: Callable[[int], bool]) -> float:
    return round(sum(1 for r in ranks if pred(r)) / len(ranks), 4) if ranks else 0.0


def _mrr(ranks: list[int], k: int) -> float:
    return round(sum(1.0 / r for r in ranks if 0 < r <= k) / len(ranks), 4) if ranks else 0.0


class AblationRunner:
    """Three-way reranker ablation through the REAL retrieval pipeline.

    Each held-out test query runs through RetrievalService (PostgreSQL + Qdrant + RRF +
    reranker); the rank of the known positive element yields Recall@5, nDCG@5 and MRR@10
    (plus MRR@3, Hit@1, Hit@3). Nothing is simulated:

    - no_reranker: RRF order (NoOpRerankerService).
    - pretrained_reranker: the configured pretrained cross-encoder (BGE-Reranker-v2-m3).
    - finetuned_reranker: the fine-tuned checkpoint; skipped (and reported) when there is none.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        checkpoint_path: str = "models/reranker-finetuned",
        document_id: str | None = None,
        access_groups: list[str] | None = None,
        limit_per_channel: int = 10,
        top_k_retrieve: int = 10,
        pretrained_reranker: RerankerService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.checkpoint_path = checkpoint_path
        self.document_id = document_id
        # Must match the groups documents are ingested with, or every query returns nothing.
        self.access_groups = access_groups or ["default", "technicians", "supervisors"]
        self.limit_per_channel = limit_per_channel
        self.top_k_retrieve = top_k_retrieve
        # Defaults to the configured pretrained cross-encoder (loaded on first use).
        self.pretrained_reranker = pretrained_reranker

    def _rerankers(self) -> tuple[dict[str, RerankerService], dict[str, str]]:
        from gridsight.retrieval.reranker import (
            FineTunedRerankerService,
            NoOpRerankerService,
            SentenceTransformerRerankerService,
        )

        rerankers: dict[str, RerankerService] = {
            "no_reranker": NoOpRerankerService(),
            "pretrained_reranker": self.pretrained_reranker
            or SentenceTransformerRerankerService(self.settings.reranker_model),
        }
        skipped: dict[str, str] = {}
        ckpt = Path(self.checkpoint_path)
        if ckpt.is_dir() and (ckpt / "config.json").exists():
            rerankers["finetuned_reranker"] = FineTunedRerankerService(
                checkpoint_path=self.checkpoint_path, strict=True
            )
        else:
            skipped["finetuned_reranker"] = f"no fine-tuned checkpoint at {self.checkpoint_path}"
        return rerankers, skipped

    def run(self, dataset: TripletDataset) -> AblationReport:
        """Execute the ablation on the test split."""
        from gridsight.evaluation.metrics import first_relevant_rank, ndcg_at_k
        from gridsight.retrieval.service import RetrievalService
        from gridsight.storage.postgres import PostgresStorageAdapter
        from gridsight.storage.qdrant import QdrantStorageAdapter

        test_triplets = dataset.test
        if not test_triplets:
            return AblationReport(metadata={"error": "No test triplets available."})

        pg = PostgresStorageAdapter(self.settings)
        qdrant = QdrantStorageAdapter(self.settings)
        rerankers, skipped = self._rerankers()
        results: list[AblationResult] = []

        for condition in ABLATION_CONDITIONS:
            # pop: each cross-encoder is released once its condition is evaluated (RAM).
            reranker = rerankers.pop(condition.name, None)
            if reranker is None:
                continue
            svc = RetrievalService(
                settings=self.settings, postgres=pg, qdrant=qdrant, reranker=reranker
            )
            start_time = time.monotonic()
            ranks: list[int] = []
            ndcgs: list[float] = []
            per_query: list[dict[str, Any]] = []
            failed = 0
            for triplet in test_triplets:
                try:
                    retrieved = svc.search_hybrid(
                        query=triplet.query,
                        document_id=self.document_id,
                        access_groups=self.access_groups,
                        limit_per_channel=self.limit_per_channel,
                        top_k_rerank=self.top_k_retrieve,
                    )
                # A failed search is not a ranking result: it is counted and reported apart,
                # never scored as "nothing retrieved".
                except Exception as exc:  # noqa: BLE001
                    logger.warning("AblationRunner: query failed: %s", exc)
                    failed += 1
                    per_query.append(
                        {
                            "query": triplet.query[:80],
                            "positive_id": triplet.positive_element_id,
                            "error": f"{type(exc).__name__}: {exc}"[:200],
                        }
                    )
                    continue
                ids = [el.element_id for el in retrieved]
                relevant = {triplet.positive_element_id}
                rank = first_relevant_rank(ids, relevant)
                ranks.append(rank)
                ndcgs.append(ndcg_at_k(ids, relevant, 5))
                per_query.append(
                    {
                        "query": triplet.query[:80],
                        "positive_id": triplet.positive_element_id,
                        "rank": rank,
                        "retrieved": ids[:5],
                    }
                )

            n = len(ranks)

            results.append(
                AblationResult(
                    condition=condition.name,
                    description=condition.description,
                    mrr_at_3=_mrr(ranks, 3),
                    hit_at_1=_frac(ranks, lambda r: r == 1),
                    hit_at_3=_frac(ranks, lambda r: 0 < r <= 3),
                    recall_at_5=_frac(ranks, lambda r: 0 < r <= 5),
                    ndcg_at_5=round(sum(ndcgs) / n, 4) if n else 0.0,
                    mrr_at_10=_mrr(ranks, 10),
                    num_queries=n,
                    failed_queries=failed,
                    evaluation_duration_seconds=round(time.monotonic() - start_time, 2),
                    per_query_details=per_query,
                )
            )

        # Conditions are compared only when each was scored on the whole test split: after a
        # failed search they would be ranked on different queries.
        failed_conditions = [r.condition for r in results if r.failed_queries]
        best = (
            max(results, key=lambda r: r.mrr_at_10).condition
            if results and not failed_conditions
            else ""
        )
        return AblationReport(
            results=results,
            best_condition=best,
            metadata={
                "conditions_with_failed_searches": failed_conditions,
                "num_test_triplets": len(test_triplets),
                "conditions_evaluated": len(results),
                "conditions_skipped": skipped,
                "checkpoint_path": self.checkpoint_path,
                "document_id": self.document_id,
            },
        )


class MLflowExperimentLogger:
    """Logs triplet generation, fine-tuning, and ablation results to MLflow."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def log_experiment(
        self,
        dataset: TripletDataset,
        fine_tuning_result: dict[str, Any] | None,
        ablation_report: AblationReport,
        experiment_name: str = "gridsight-m4-reranker-ablation",
    ) -> str:
        """Log a complete M4 experiment run to MLflow.

        Returns the MLflow run ID.
        """
        import mlflow

        # The tracking server runs with --serve-artifacts: artifacts are uploaded through it
        # over HTTP, so this client needs no S3 credentials (none are put in os.environ).
        previous_uri = mlflow.get_tracking_uri()
        mlflow.set_tracking_uri(self.settings.mlflow_tracking_uri)

        try:
            # Create or get experiment
            experiment = mlflow.get_experiment_by_name(experiment_name)
            if experiment is None:
                experiment_id = mlflow.create_experiment(experiment_name)
            else:
                experiment_id = experiment.experiment_id

            with mlflow.start_run(
                experiment_id=experiment_id,
                run_name="m4-reranker-ablation",
            ) as run:
                run_id = str(run.info.run_id)

                # 1. Log dataset parameters
                partitioning = dataset.metadata.get("partitioning", {})
                mlflow.log_params(
                    {
                        "dataset_total_triplets": dataset.total,
                        "dataset_train_count": len(dataset.train),
                        "dataset_val_count": len(dataset.val),
                        "dataset_test_count": len(dataset.test),
                        "partitioning_method": "section_based",
                        "train_pages": str(sorted(partitioning.get("train_pages", []))),
                        "val_pages": str(sorted(partitioning.get("val_pages", []))),
                        "test_pages": str(sorted(partitioning.get("test_pages", []))),
                    }
                )

                # 2. Log fine-tuning metrics if available
                if fine_tuning_result:
                    mlflow.log_params(
                        {
                            "ft_model": fine_tuning_result.get("model_name", "unknown"),
                            "ft_epochs": fine_tuning_result.get("epochs", 0),
                            "ft_learning_rate": fine_tuning_result.get("learning_rate", 0),
                        }
                    )
                    mlflow.log_metrics(
                        {
                            "ft_best_val_loss": fine_tuning_result.get("best_val_loss", 0),
                            "ft_final_train_loss": fine_tuning_result.get("final_train_loss", 0),
                            "ft_duration_seconds": fine_tuning_result.get(
                                "training_duration_seconds", 0
                            ),
                        }
                    )

                    # Per-epoch metrics (val_score from the CERerankingEvaluator callback)
                    for m in fine_tuning_result.get("metrics_history", []):
                        epoch = int(m.get("epoch", 0))
                        step_metrics: dict[str, float] = {}
                        for key in (
                            "train_loss",
                            "val_loss",
                            "accuracy",
                            "val_score",
                            "best_val_score_so_far",
                        ):
                            if key in m:
                                step_metrics[f"ft_{key}"] = float(m[key])
                        if step_metrics:
                            mlflow.log_metrics(step_metrics, step=epoch)

                # 3. Log ablation results (all metrics including extended ones)
                for result in ablation_report.results:
                    prefix = f"ablation_{result.condition}"
                    # A condition with no scored query logs its counts only, no 0.0 scores.
                    mlflow.log_metrics(
                        {
                            **{f"{prefix}_{k}": v for k, v in result.scores().items()},
                            f"{prefix}_num_queries": result.num_queries,
                            f"{prefix}_failed_queries": result.failed_queries,
                        }
                    )

                mlflow.log_param("ablation_best_condition", ablation_report.best_condition)

                # 4. Log dataset and report as artifacts
                with tempfile.TemporaryDirectory() as tmpdir:
                    dataset_path = Path(tmpdir) / "triplet_dataset.json"
                    dataset_path.write_text(dataset.to_json(), encoding="utf-8")
                    mlflow.log_artifact(str(dataset_path), artifact_path="m4_data")

                    report_path = Path(tmpdir) / "ablation_report.json"
                    report_path.write_text(ablation_report.to_json(), encoding="utf-8")
                    mlflow.log_artifact(str(report_path), artifact_path="m4_data")

            return run_id
        finally:
            if previous_uri:
                mlflow.set_tracking_uri(previous_uri)
