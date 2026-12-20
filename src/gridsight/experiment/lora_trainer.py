"""LoRA fine-tuning of a cross-encoder reranker on grouped data.

Standalone on purpose (torch, transformers and peft only, no GridSight import): the same file
runs on a Kaggle GPU and locally on CPU.

    python lora_trainer.py --data dataset.jsonl --config train_config.json --out run/
    python lora_trainer.py ... --limit-groups 100 --epochs 1      # pilot: measures the speed

Each training group is one question with one positive and its negatives (out-of-domain
groups: negatives only). The loss combines
- a listwise term: softmax cross-entropy putting the positive first among its group, which is
  what nDCG@5 / MRR@10 reward, and
- a pointwise binary cross-entropy on every pair, which keeps the scores calibrated
  probabilities, so the relevance floor can refuse when nothing answers.

Validation runs before training (the pretrained baseline) and after every epoch, ranking each
validation group's own candidates; the best epoch's adapter is kept and training stops early
when validation nDCG@5 stops improving. These in-group numbers are a training signal only:
the decision to use the adapter is made by GridSight's promotion gate on the live retrieval.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

ADAPTER_DIR = "adapter"
REPORT_FILE = "train_report.json"


@dataclass
class TrainConfig:
    """Hyperparameters (all written to the training report)."""

    base_model: str = "BAAI/bge-reranker-base"
    revision: str | None = None
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    target_modules: list[str] = field(default_factory=lambda: ["query", "key", "value"])
    epochs: int = 2
    learning_rate: float = 2e-4
    groups_per_step: int = 4
    max_negatives: int = 7
    max_length: int = 256
    warmup_ratio: float = 0.1
    bce_weight: float = 0.5
    patience: int = 1
    seed: int = 42
    fp16: bool = True
    limit_groups: int | None = None
    log_every: int = 10

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainConfig:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


# --------------------------------------------------------------------------- data


def load_groups(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Records of dataset.jsonl by split."""
    file = path / "dataset.jsonl" if path.is_dir() else path
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for line in file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            by_split.setdefault(record["split"], []).append(record)
    return by_split


def file_sha256(path: Path) -> str:
    file = path / "dataset.jsonl" if path.is_dir() else path
    return hashlib.sha256(file.read_bytes()).hexdigest()


def training_group(
    record: dict[str, Any], max_negatives: int, rng: random.Random
) -> tuple[str, list[str], list[float]]:
    """(query, passages, labels) for one step: one positive first (if any), then negatives."""
    negatives = [n["text"] for n in record["negatives"]][:max_negatives]
    if record["positives"]:
        positive = rng.choice(record["positives"])["text"]
        return record["query"], [positive, *negatives], [1.0] + [0.0] * len(negatives)
    return record["query"], negatives, [0.0] * len(negatives)


# --------------------------------------------------------------------------- metrics


def ranking_metrics(scores: list[float], labels: list[float]) -> tuple[float, float]:
    """(nDCG@5, MRR@10) of one group's candidates ranked by score (binary relevance)."""
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    rel = [labels[i] for i in order]
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel[:5]))
    ideal = sorted(labels, reverse=True)
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal[:5]))
    first = next((i + 1 for i, r in enumerate(rel) if r > 0), 0)
    mrr = 1.0 / first if 0 < first <= 10 else 0.0
    return (dcg / idcg if idcg else 0.0), mrr


def group_loss(
    logits: Any, labels: Any, sizes: list[int], has_positive: list[bool], bce_weight: float
) -> Any:
    """Listwise cross-entropy (positive at index 0 of each group) + weighted pointwise BCE."""
    import torch
    from torch.nn import functional as fn

    bce = fn.binary_cross_entropy_with_logits(logits, labels)
    listwise = []
    start = 0
    for size, positive in zip(sizes, has_positive, strict=True):
        if positive:
            group = logits[start : start + size].unsqueeze(0)
            listwise.append(
                fn.cross_entropy(group, torch.zeros(1, dtype=torch.long, device=logits.device))
            )
        start += size
    lw = torch.stack(listwise).mean() if listwise else logits.new_zeros(())
    return lw + bce_weight * bce


# --------------------------------------------------------------------------- model


def load_model(cfg: TrainConfig) -> tuple[Any, Any]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(  # type: ignore[no-untyped-call]
        cfg.base_model, revision=cfg.revision
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.base_model, revision=cfg.revision, num_labels=1
    )
    return model, tokenizer


def add_lora(model: Any, cfg: TrainConfig) -> Any:
    from peft import LoraConfig, TaskType, get_peft_model

    head = "classifier" if hasattr(model, "classifier") else "score"
    lora = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules),
        modules_to_save=[head],
    )
    return get_peft_model(model, lora)


def _encode(tokenizer: Any, query: str, passages: list[str], max_length: int, device: Any) -> Any:
    batch = tokenizer(
        [query] * len(passages),
        passages,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return {k: v.to(device) for k, v in batch.items()}


def score_group(
    model: Any, tokenizer: Any, query: str, passages: list[str], cfg: TrainConfig, device: Any
) -> list[float]:
    """Relevance probabilities of `passages` for `query` (eval mode, no gradient)."""
    import torch

    with torch.no_grad(), _autocast(device, cfg):
        logits = model(**_encode(tokenizer, query, passages, cfg.max_length, device)).logits
    return [float(x) for x in torch.sigmoid(logits.float().view(-1))]


def _autocast(device: Any, cfg: TrainConfig) -> Any:
    import contextlib

    import torch

    if device.type == "cuda" and cfg.fp16:
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def evaluate(
    model: Any, tokenizer: Any, groups: list[dict[str, Any]], cfg: TrainConfig, device: Any
) -> dict[str, float | int]:
    """In-group ranking (nDCG@5, MRR@10) and out-of-domain top score, on validation groups."""
    model.eval()
    ndcgs: list[float] = []
    mrrs: list[float] = []
    ood_top: list[float] = []
    pos_scores: list[float] = []
    for record in groups:
        passages = [p["text"] for p in record["positives"]] + [
            n["text"] for n in record["negatives"]
        ]
        labels = [1.0] * len(record["positives"]) + [0.0] * len(record["negatives"])
        if not passages:
            continue
        scores = score_group(model, tokenizer, record["query"], passages, cfg, device)
        if record["positives"]:
            ndcg, mrr = ranking_metrics(scores, labels)
            ndcgs.append(ndcg)
            mrrs.append(mrr)
            pos_scores.append(max(scores[: len(record["positives"])]))
        else:
            ood_top.append(max(scores))

    def mean(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    return {
        "ndcg_at_5": mean(ndcgs),
        "mrr_at_10": mean(mrrs),
        "positive_score_mean": mean(pos_scores),
        "ood_top_score_mean": mean(ood_top),
        "in_domain_groups": len(ndcgs),
        "ood_groups": len(ood_top),
    }


# --------------------------------------------------------------------------- training


def train(
    data: Path,
    out_dir: Path,
    cfg: TrainConfig,
    model: Any = None,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Train a LoRA adapter; writes <out>/adapter (best epoch) and <out>/train_report.json."""
    import torch
    from transformers import get_linear_schedule_with_warmup

    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)  # noqa: S311  # nosec B311 - data shuffling
    splits = load_groups(data)
    train_groups = splits["train"]
    full_train_size = len(train_groups)
    if cfg.limit_groups:
        train_groups = rng.sample(train_groups, min(cfg.limit_groups, len(train_groups)))
    val_groups = splits["val"]
    if not train_groups:
        raise ValueError("The dataset has no training group")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model is None or tokenizer is None:
        model, tokenizer = load_model(cfg)
    model = add_lora(model, cfg).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"device={device} trainable={trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    steps_per_epoch = math.ceil(len(train_groups) / cfg.groups_per_step)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=cfg.learning_rate
    )
    scheduler = get_linear_schedule_with_warmup(  # type: ignore[no-untyped-call]
        optimizer,
        num_warmup_steps=max(1, int(cfg.warmup_ratio * steps_per_epoch * cfg.epochs)),
        num_training_steps=steps_per_epoch * cfg.epochs,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and cfg.fp16)

    started = time.monotonic()
    history: list[dict[str, Any]] = []
    baseline = evaluate(model, tokenizer, val_groups, cfg, device) if val_groups else {}
    print(f"epoch 0 (pretrained) val: {baseline}")
    best_ndcg = float(baseline.get("ndcg_at_5", -1.0)) if val_groups else -1.0
    best_epoch = 0
    stale = 0
    step_times: list[float] = []
    adapter_path = out_dir / ADAPTER_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = list(train_groups)
        rng.shuffle(order)
        epoch_loss = 0.0
        for step in range(steps_per_epoch):
            t0 = time.monotonic()
            batch = order[step * cfg.groups_per_step : (step + 1) * cfg.groups_per_step]
            queries: list[str] = []
            passages: list[str] = []
            labels: list[float] = []
            sizes: list[int] = []
            positive: list[bool] = []
            for record in batch:
                query, texts, labs = training_group(record, cfg.max_negatives, rng)
                queries += [query] * len(texts)
                passages += texts
                labels += labs
                sizes.append(len(texts))
                positive.append(bool(record["positives"]))
            enc = tokenizer(
                queries,
                passages,
                padding=True,
                truncation=True,
                max_length=cfg.max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            with _autocast(device, cfg):
                logits = model(**enc).logits.view(-1)
            loss = group_loss(
                logits.float(), torch.tensor(labels, device=device), sizes, positive, cfg.bce_weight
            )
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            epoch_loss += float(loss.detach())
            step_times.append(time.monotonic() - t0)
            if (step + 1) % cfg.log_every == 0 or step + 1 == steps_per_epoch:
                per_step = sum(step_times[-cfg.log_every :]) / len(step_times[-cfg.log_every :])
                left = per_step * (steps_per_epoch * (cfg.epochs - epoch + 1) - step - 1)
                print(
                    f"epoch {epoch} step {step + 1}/{steps_per_epoch} loss={float(loss.detach()):.4f} "
                    f"{per_step:.2f}s/step eta={left / 60:.1f} min"
                )
        metrics = evaluate(model, tokenizer, val_groups, cfg, device) if val_groups else {}
        entry = {"epoch": epoch, "train_loss": round(epoch_loss / steps_per_epoch, 4), **metrics}
        history.append(entry)
        print(f"epoch {epoch} val: {entry}")
        ndcg = float(metrics.get("ndcg_at_5", 0.0))
        if not val_groups or ndcg > best_ndcg:
            best_ndcg, best_epoch, stale = ndcg, epoch, 0
            model.save_pretrained(adapter_path)
        else:
            stale += 1
            if stale >= cfg.patience:
                print(f"early stop: no validation nDCG@5 gain for {stale} epoch(s)")
                break

    duration = time.monotonic() - started
    per_step = sum(step_times) / len(step_times) if step_times else 0.0
    report: dict[str, Any] = {
        "config": asdict(cfg),
        "data_sha256": file_sha256(data),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "trainable_parameters": trainable,
        "total_parameters": total,
        "train_groups_used": len(train_groups),
        "train_groups_available": full_train_size,
        "val_groups": len(val_groups),
        "baseline_val": baseline,
        "history": history,
        "best_epoch": best_epoch,
        "adapter_saved": best_epoch > 0,
        "seconds_per_step": round(per_step, 3),
        "training_seconds": round(duration, 1),
        # Time a full run would take at the measured speed (pilot runs use limit_groups).
        "projected_full_run_minutes": round(
            per_step * math.ceil(full_train_size / cfg.groups_per_step) * cfg.epochs / 60, 1
        ),
    }
    if best_epoch == 0:
        print("No epoch beat the pretrained model on validation: no adapter saved.")
    (out_dir / REPORT_FILE).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"done in {duration / 60:.1f} min; best epoch {best_epoch}; projected full run "
        f"{report['projected_full_run_minutes']} min; report: {out_dir / REPORT_FILE}"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True, type=Path, help="dataset.jsonl or its folder")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", type=Path, help="train_config.json (defaults otherwise)")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--limit-groups", type=int, help="pilot: train on N groups only")
    args = parser.parse_args(argv)
    raw = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    cfg = TrainConfig.from_dict(raw)
    if args.epochs:
        cfg.epochs = args.epochs
    if args.limit_groups:
        cfg.limit_groups = args.limit_groups
    train(args.data, args.out, cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
