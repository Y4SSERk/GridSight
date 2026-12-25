"""Bring a LoRA adapter trained elsewhere (Kaggle) back, and promote it only if it ranks better.

    uv run gridsight import-reranker-adapter --adapter gridsight_reranker_lora.zip \\
        --data data/finetuning/rerank_v1

1. The run must come from this dataset (same sha256) and this base model (same pinned commit).
2. The adapter is merged into the base weights: the result is an ordinary cross-encoder, which
   the API loads unchanged and at the same speed.
3. Gates, all through the live retrieval, pretrained vs fine-tuned:
   - nDCG@5 / MRR@10 on the dataset's held-out test questions (`promotion_decision`);
   - out-of-domain test questions refused at the relevance floor: no fewer than before;
   - optionally, no nDCG@5 regression on the human-written evaluation set.
4. Promoted to `settings.finetuned_reranker_path`, or deleted; the report is kept either way.
"""

from __future__ import annotations

import gc
import json
import logging
import shutil
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from gridsight.config import Settings, get_settings
from gridsight.experiment.lora_trainer import ADAPTER_DIR, REPORT_FILE, file_sha256

if TYPE_CHECKING:
    from gridsight.experiment.triplet_generator import TripletDataset

logger = logging.getLogger(__name__)


def extract_run(adapter: Path, workdir: Path) -> Path:
    """The run folder (adapter/ + train_report.json) of a zip or a directory."""
    if adapter.is_dir():
        root = adapter
    elif zipfile.is_zipfile(adapter):
        target = workdir.resolve()
        with zipfile.ZipFile(adapter) as zf:
            for name in zf.namelist():
                # Refuse entries that would land outside the extraction folder.
                if not (target / name).resolve().is_relative_to(target):
                    raise ValueError(f"Unsafe path in {adapter.name}: {name}")
            zf.extractall(target)
        root = target
    else:
        raise ValueError(f"{adapter} is neither a folder nor a zip file")
    report = next(root.rglob(REPORT_FILE), None)
    if report is None:
        raise ValueError(f"No {REPORT_FILE} in {adapter}")
    run = report.parent
    if not (run / ADAPTER_DIR / "adapter_config.json").is_file():
        raise ValueError("The run saved no adapter (no epoch beat the pretrained model)")
    return run


def check_run(run: Path, data: Path, settings: Settings) -> dict[str, Any]:
    """The training report, after checking the run matches this dataset and base model."""
    report: dict[str, Any] = json.loads((run / REPORT_FILE).read_text(encoding="utf-8"))
    cfg = report.get("config", {})
    expected = (settings.reranker_model, settings.reranker_revision or None)
    trained = (cfg.get("base_model"), cfg.get("revision") or None)
    if trained != expected:
        raise ValueError(
            f"The adapter was trained on {trained[0]}@{trained[1]}, but this installation uses "
            f"{expected[0]}@{expected[1]} (RERANKER_MODEL / RERANKER_REVISION)"
        )
    if report.get("data_sha256") != file_sha256(data):
        raise ValueError(
            "The adapter was trained on another dataset.jsonl: its test split cannot judge it"
        )
    return report


def merge_adapter(run: Path, settings: Settings, out_dir: Path) -> None:
    """Merge the LoRA weights into the base model and save a plain cross-encoder."""
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    revision = settings.reranker_revision or None
    base = AutoModelForSequenceClassification.from_pretrained(
        settings.reranker_model, revision=revision, num_labels=1
    )
    merged = PeftModel.from_pretrained(base, str(run / ADAPTER_DIR)).merge_and_unload()
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out_dir)
    tokenizer = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
        settings.reranker_model, revision=revision
    )
    tokenizer.save_pretrained(out_dir)


def test_triplets(records: list[dict[str, Any]]) -> TripletDataset:
    """The dataset's in-domain test questions, in the shape AblationRunner scores."""
    from gridsight.experiment.triplet_generator import Triplet, TripletDataset

    test = []
    for r in records:
        if r["split"] != "test" or not r["positives"] or not r["negatives"]:
            continue
        pos, neg = r["positives"][0], r["negatives"][0]
        test.append(
            Triplet(
                query=r["query"],
                positive=pos["text"],
                negative=neg["text"],
                positive_element_id=pos["element_id"],
                negative_element_id=neg["element_id"],
                positive_page=int(pos["page"]),
                negative_page=int(neg["page"]),
                generation_method=f"{r['source']}:{r['style']}",
                also_relevant=tuple(p["element_id"] for p in r["positives"][1:]),
            )
        )
    return TripletDataset(test=test, metadata={"source": "grouped dataset (test split)"})


def ood_refusals(
    records: list[dict[str, Any]], models: dict[str, str], settings: Settings
) -> dict[str, Any]:
    """Share of out-of-domain test questions whose best candidate scores under the floor."""
    from gridsight.retrieval.reranker import SentenceTransformerRerankerService

    ood = [r for r in records if r["split"] == "test" and r["kind"] == "out_of_domain"]
    floor = settings.retrieval_min_relevance
    if not ood or floor <= 0:
        return {"measured": False, "reason": "no out-of-domain test question or no floor"}
    result: dict[str, Any] = {"measured": True, "floor": floor, "questions": len(ood)}
    for name, model in models.items():
        revision = settings.reranker_revision if model == settings.reranker_model else ""
        scorer = SentenceTransformerRerankerService(
            model, max_length=settings.reranker_max_length, revision=revision
        )
        refused = sum(
            max(scorer.score_pairs(r["query"], [n["text"] for n in r["negatives"]])) < floor
            for r in ood
        )
        result[name] = round(refused / len(ood), 4)
        del scorer
        gc.collect()  # one cross-encoder in memory at a time
    return result


def run_adapter_promotion(
    adapter: Path,
    data: Path,
    settings: Settings | None = None,
    reference_dataset: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge, gate and promote (or discard) an adapter; returns the report."""
    from gridsight.experiment.ablation import AblationRunner
    from gridsight.experiment.rerank_dataset import load_records
    from gridsight.experiment.reranker_adaptation import (
        promote_or_discard,
        promotion_decision,
        reference_ndcg,
        write_report,
    )

    cfg = settings or get_settings()
    records = load_records(data)
    test = test_triplets(records)
    if not test.test:
        raise ValueError("The dataset has no in-domain test question: nothing to gate on")

    final_dir = Path(cfg.finetuned_reranker_path)
    candidate = final_dir.with_name(f"{final_dir.name}.candidate")
    shutil.rmtree(candidate, ignore_errors=True)
    with tempfile.TemporaryDirectory() as tmp:
        run = extract_run(adapter, Path(tmp))
        training = check_run(run, data, cfg)
        merge_adapter(run, cfg, candidate)
    gc.collect()

    ablation = AblationRunner(settings=cfg, checkpoint_path=str(candidate)).run(test)
    by_condition = {r.condition: r for r in ablation.results}
    promoted, decision = promotion_decision(
        by_condition["pretrained_reranker"], by_condition["finetuned_reranker"]
    )
    refusals = ood_refusals(
        records, {"pretrained": cfg.reranker_model, "finetuned": str(candidate)}, cfg
    )
    if refusals["measured"]:
        ood_ok = refusals["finetuned"] >= refusals["pretrained"]
        decision += (
            f"; out-of-domain refused {refusals['pretrained']:.2%} -> {refusals['finetuned']:.2%}"
            f" (need no drop): {'ok' if ood_ok else 'regression'}"
        )
        promoted = promoted and ood_ok
    reference: dict[str, float] = {}
    if reference_dataset is not None:
        reference = reference_ndcg(cfg, reference_dataset, str(candidate))
        ref_ok = reference["finetuned"] >= reference["pretrained"]
        decision += (
            f"; reference nDCG@5 {reference['pretrained']:.4f} -> {reference['finetuned']:.4f}"
            f" (need no regression): {'ok' if ref_ok else 'regression'}"
        )
        promoted = promoted and ref_ok

    promote_or_discard(candidate, final_dir, promoted)
    report: dict[str, Any] = {
        "method": "lora",
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "base_model": cfg.reranker_model,
        "base_revision": cfg.reranker_revision or None,
        "dataset_sha256": training.get("data_sha256"),
        "training": {
            k: training.get(k)
            for k in ("device_name", "trainable_parameters", "total_parameters", "best_epoch",
                      "baseline_val", "history", "training_seconds", "train_groups_used")
        },
        "test_questions": len(test.test),
        "ablation": {r.condition: r.to_dict() for r in ablation.results},
        "out_of_domain_refusals": refusals,
        "reference_ndcg_at_5": reference or None,
        "promoted": promoted,
        "checkpoint": str(final_dir) if promoted else None,
        "decision": decision,
    }  # fmt: skip
    report_path = write_report(final_dir, report)
    logger.info("Adapter import: %s (report: %s)", decision, report_path)
    return report
