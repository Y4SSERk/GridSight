"""Reranker adaptation run: triplets -> fine-tuning -> held-out ablation -> promotion.

    uv run gridsight finetune-reranker --document-id <DOCUMENT_ID> [--epochs 2] [--mlflow]

The checkpoint is trained into a candidate directory and evaluated against the pretrained
reranker on the held-out test split, through the real retrieval pipeline. It is promoted to
`settings.finetuned_reranker_path` (which the API then loads) only if it clearly improves the
top-5 ranking (see `promotion_decision`); otherwise it is deleted. Either way the measured
comparison is written to `<finetuned_reranker_path>.report.json` and, optionally, logged to
MLflow.
"""

from __future__ import annotations

import gc
import json
import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from gridsight.config import Settings, get_settings

logger = logging.getLogger(__name__)

EXPERIMENT_NAME = "gridsight-reranker-adaptation"
# The answer is generated from the top-5 reranked elements, so nDCG@5 is the deciding metric;
# a checkpoint must beat it by a margin above run-to-run noise without hurting MRR@10.
MIN_NDCG5_GAIN = 0.01
MAX_MRR10_LOSS = 0.01


def promotion_decision(pretrained: Any, finetuned: Any) -> tuple[bool, str]:
    """Promote only a clear top-5 ranking gain that does not degrade MRR@10.

    Never on a run where searches failed: the two conditions would then be compared on
    different queries, and an outage could pass for a ranking difference.
    """
    failed = {
        name: getattr(result, "failed_queries", 0)
        for name, result in (("pretrained", pretrained), ("fine-tuned", finetuned))
    }
    if any(failed.values()):
        counts = ", ".join(f"{name} {n}" for name, n in failed.items())
        return False, f"failed searches ({counts}): fix the retrieval backend and re-run: discarded"
    gain = finetuned.ndcg_at_5 - pretrained.ndcg_at_5
    mrr_delta = finetuned.mrr_at_10 - pretrained.mrr_at_10
    promoted = gain >= MIN_NDCG5_GAIN and mrr_delta >= -MAX_MRR10_LOSS
    return promoted, (
        f"nDCG@5 {pretrained.ndcg_at_5:.4f} -> {finetuned.ndcg_at_5:.4f} ({gain:+.4f}, "
        f"need >= +{MIN_NDCG5_GAIN}); MRR@10 {pretrained.mrr_at_10:.4f} -> "
        f"{finetuned.mrr_at_10:.4f} ({mrr_delta:+.4f}, need >= -{MAX_MRR10_LOSS}): "
        + ("promoted" if promoted else "discarded")
    )


def promote_or_discard(candidate: Path, final_dir: Path, promoted: bool) -> None:
    """Move a promoted candidate to `final_dir` (which the API loads); delete it otherwise."""
    if promoted:
        shutil.rmtree(final_dir, ignore_errors=True)
        candidate.rename(final_dir)
    else:
        shutil.rmtree(candidate, ignore_errors=True)


def write_report(final_dir: Path, report: dict[str, Any]) -> Path:
    """Write `<final_dir>.report.json` (kept whether or not the checkpoint was promoted)."""
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    report_path = final_dir.with_name(f"{final_dir.name}.report.json")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report_path


def reference_ndcg(
    settings: Settings, dataset: dict[str, Any], checkpoint: str
) -> dict[str, float]:
    """Retrieval-only nDCG@5 on a reference dataset, pretrained vs fine-tuned reranker."""
    from gridsight.evaluation.harness import run_evaluation
    from gridsight.retrieval.reranker import SentenceTransformerRerankerService
    from gridsight.retrieval.service import RetrievalService

    scores: dict[str, float] = {}
    for name, model in (("pretrained", settings.reranker_model), ("finetuned", checkpoint)):
        retrieval = RetrievalService(
            settings=settings, reranker=SentenceTransformerRerankerService(model)
        )
        summary = run_evaluation(dataset, retrieval=retrieval, end_to_end=False).summary()
        scores[name] = float(summary["ndcg_at_5"] or 0.0)
        del retrieval
        gc.collect()  # one cross-encoder in memory at a time
    return scores


def run_reranker_adaptation(
    document_id: str,
    settings: Settings | None = None,
    epochs: int = 2,
    learning_rate: float = 2e-5,
    batch_size: int = 8,
    trainable_layers: int | None = 4,
    triplets_per_element: int = 3,
    seed: int = 42,
    log_to_mlflow: bool = False,
    reference_dataset: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train, evaluate and (if better) promote a fine-tuned reranker; returns the report.

    `reference_dataset` (an evaluation dataset, see `gridsight evaluate`) adds a second gate:
    no nDCG@5 regression on human-written questions.
    """
    from gridsight.experiment.ablation import AblationRunner, MLflowExperimentLogger
    from gridsight.experiment.fine_tuning import RerankerFineTuner
    from gridsight.experiment.triplet_generator import TripletGenerator
    from gridsight.storage.postgres import PostgresStorageAdapter

    cfg = settings or get_settings()

    pg = PostgresStorageAdapter(cfg)
    active = pg.get_active_revision(document_id)
    if active is None:
        raise ValueError(f"Document {document_id} has no active revision")
    elements = pg.get_elements_by_revision(UUID(str(active["id"])))
    dataset = TripletGenerator(seed=seed).generate(
        elements, triplets_per_element=triplets_per_element
    )
    if not dataset.train or not dataset.test:
        raise ValueError(f"Not enough material in {document_id} to build train/test triplets")

    final_dir = Path(cfg.finetuned_reranker_path)
    candidate = final_dir.with_name(f"{final_dir.name}.candidate")
    shutil.rmtree(candidate, ignore_errors=True)
    tuner = RerankerFineTuner(
        model_name=cfg.reranker_model,
        output_dir=str(candidate),
        seed=seed,
        trainable_layers=trainable_layers,
    )
    training = tuner.train(
        dataset, epochs=epochs, learning_rate=learning_rate, batch_size=batch_size
    )
    gc.collect()  # release the training copy of the model before the ablation loads others

    ablation = AblationRunner(
        settings=cfg, checkpoint_path=str(candidate), document_id=document_id
    ).run(dataset)
    by_condition = {r.condition: r for r in ablation.results}
    promoted, decision = promotion_decision(
        by_condition["pretrained_reranker"], by_condition["finetuned_reranker"]
    )
    reference: dict[str, float] = {}
    if reference_dataset is not None:
        # Synthetic triplets can reward learning their query templates: a checkpoint must also
        # not rank worse on the human-written reference questions.
        reference = reference_ndcg(cfg, reference_dataset, str(candidate))
        ref_ok = reference["finetuned"] >= reference["pretrained"]
        decision += (
            f"; reference nDCG@5 {reference['pretrained']:.4f} -> {reference['finetuned']:.4f}"
            f" (need no regression): {'ok' if ref_ok else 'regression'}"
        )
        promoted = promoted and ref_ok

    promote_or_discard(candidate, final_dir, promoted)

    report: dict[str, Any] = {
        "document_id": document_id,
        "revision": str(active["revision"]),
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "base_model": cfg.reranker_model,
        "triplets": {"train": len(dataset.train), "val": len(dataset.val),
                     "test": len(dataset.test)},
        "training": training.to_dict(),
        "ablation": {
            r.condition: {
                "mrr_at_10": r.mrr_at_10,
                "ndcg_at_5": r.ndcg_at_5,
                "recall_at_5": r.recall_at_5,
                "hit_at_1": r.hit_at_1,
                "num_queries": r.num_queries,
            }
            for r in ablation.results
        },
        "reference_ndcg_at_5": reference or None,
        "promoted": promoted,
        "checkpoint": str(final_dir) if promoted else None,
        "decision": decision,
    }  # fmt: skip
    report_path = write_report(final_dir, report)
    logger.info("Reranker adaptation: %s (report: %s)", report["decision"], report_path)

    if log_to_mlflow:
        report["mlflow_run_id"] = MLflowExperimentLogger(cfg).log_experiment(
            dataset=dataset,
            fine_tuning_result=training.to_dict(),
            ablation_report=ablation,
            experiment_name=EXPERIMENT_NAME,
        )
    return report
