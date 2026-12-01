"""Cross-encoder fine-tuning pipeline on domain-specific triplets.

Real SentenceTransformers CrossEncoder training; nothing is simulated. On CPU-only hosts,
`trainable_layers` freezes all but the top encoder layers (plus the classification head),
which keeps memory and time within reach of a laptop while still adapting the ranking.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from torch.utils.data import Dataset

    from gridsight.experiment.triplet_generator import TripletDataset

logger = logging.getLogger(__name__)


@dataclass
class FineTuningResult:
    """Result of a cross-encoder fine-tuning run."""

    model_name: str
    num_train_triplets: int
    num_val_triplets: int
    epochs: int
    learning_rate: float
    best_val_loss: float
    final_train_loss: float
    training_duration_seconds: float
    output_path: str | None = None
    metrics_history: list[dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "num_train_triplets": self.num_train_triplets,
            "num_val_triplets": self.num_val_triplets,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "best_val_loss": self.best_val_loss,
            "final_train_loss": self.final_train_loss,
            "training_duration_seconds": self.training_duration_seconds,
            "output_path": self.output_path,
            "metrics_history": self.metrics_history,
        }


class RerankerFineTuner:
    """GPU/CPU cross-encoder fine-tuning using SentenceTransformers.

    Requires `sentence-transformers` and a compatible PyTorch backend.
    Uses pairwise binary cross-entropy (BinaryCrossEntropyLoss via SentenceTransformers
    CrossEncoder.fit) with per-epoch validation via CERerankingEvaluator.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        output_dir: str = "models/reranker-finetuned",
        seed: int = 42,
        device: str | None = None,
        trainable_layers: int | None = None,
        max_length: int = 256,
    ) -> None:
        self.model_name = model_name
        self.output_dir = output_dir
        self.seed = seed
        # None trains every layer; N trains only the top N encoder layers + the head.
        self.trainable_layers = trainable_layers
        self.max_length = max_length
        # Auto-detect device: use CUDA if available, else CPU
        self.device = device or _detect_device()

    def train(
        self,
        dataset: TripletDataset,
        epochs: int = 3,
        learning_rate: float = 2e-5,
        batch_size: int = 16,
    ) -> FineTuningResult:
        """Execute actual cross-encoder fine-tuning with per-epoch metric tracking.

        Training uses binary cross-entropy on (query, passage) pairs labelled 1
        (positive) or 0 (negative).  After each epoch the CERerankingEvaluator
        scores the validation set; the best checkpoint is saved automatically by
        SentenceTransformers to ``output_path``.

        Returns a FineTuningResult with populated metrics_history and best_val_loss.
        """
        import torch
        from sentence_transformers import CrossEncoder, InputExample
        from sentence_transformers.cross_encoder.evaluation import (
            CERerankingEvaluator,
        )
        from torch.utils.data import DataLoader

        # Reproducibility
        torch.manual_seed(self.seed)

        logger.info(
            "RerankerFineTuner: model=%s device=%s epochs=%d lr=%g batch=%d",
            self.model_name,
            self.device,
            epochs,
            learning_rate,
            batch_size,
        )

        start_time = time.monotonic()

        # --- Training pairs ---
        train_samples: list[InputExample] = []
        for t in dataset.train:
            train_samples.append(InputExample(texts=[t.query, t.positive], label=1.0))
            train_samples.append(InputExample(texts=[t.query, t.negative], label=0.0))

        train_dataloader: DataLoader[Any] = DataLoader(
            cast("Dataset[Any]", train_samples),
            shuffle=True,
            batch_size=batch_size,
        )

        # --- Validation evaluator ---
        val_samples: list[dict[str, Any]] = [
            {
                "query": t.query,
                "positive": [t.positive],
                "negative": [t.negative],
            }
            for t in dataset.val
        ]
        evaluator = CERerankingEvaluator(val_samples, at_k=3, name="val") if val_samples else None

        # --- Per-epoch metric collection via callback ---
        metrics_history: list[dict[str, float]] = []
        best_val_score: float = -1.0

        def _epoch_callback(score: float, epoch: int, _steps: int) -> None:
            nonlocal best_val_score
            best_val_score = max(best_val_score, score)
            metrics_history.append(
                {
                    "epoch": epoch,
                    "val_score": round(float(score), 4),
                    "best_val_score_so_far": round(best_val_score, 4),
                }
            )
            logger.info("Epoch %d — val_score=%.4f (best=%.4f)", epoch, score, best_val_score)

        # --- Initialise model ---
        model = CrossEncoder(
            self.model_name, num_labels=1, device=self.device, max_length=self.max_length
        )
        trainable, total = _freeze_lower_layers(model.model, self.trainable_layers)
        logger.info("Trainable parameters: %d / %d", trainable, total)

        output_path = Path(self.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # --- Train ---
        # CrossEncoder.fit callback: Callable[[float, int, int], None] = (score, epoch, steps)
        # The parameter is typed as non-optional, so we cast None explicitly when
        # there is no evaluator to satisfy Mypy without using Any on the whole call.
        from typing import cast as _cast

        fit_callback: Any = _cast("Any", _epoch_callback if evaluator else None)
        model.fit(
            train_dataloader=train_dataloader,
            evaluator=cast("Any", evaluator),
            epochs=epochs,
            warmup_steps=max(1, int(len(train_dataloader) * 0.1)),
            output_path=str(output_path),
            optimizer_params={"lr": learning_rate},
            callback=fit_callback,
            show_progress_bar=False,
        )

        duration = time.monotonic() - start_time

        # Save reproducibility metadata alongside the model checkpoint
        meta_path = output_path / "training_metadata.json"
        meta: dict[str, Any] = {
            "base_model": self.model_name,
            "seed": self.seed,
            "device": self.device,
            "epochs": epochs,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "max_length": self.max_length,
            "trainable_layers": self.trainable_layers,
            "trainable_parameters": trainable,
            "total_parameters": total,
            "num_train_pairs": len(train_samples),
            "num_val_triplets": len(dataset.val),
            "best_val_score": round(best_val_score, 4),
            "training_duration_seconds": round(duration, 2),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        logger.info("Checkpoint saved to %s (best_val_score=%.4f)", output_path, best_val_score)

        # CERerankingEvaluator returns a *higher-is-better* MRR@k score;
        # expose as best_val_loss = 1 - best_val_score for consistent naming.
        best_val_loss = round(1.0 - best_val_score, 4) if best_val_score >= 0 else 0.0

        return FineTuningResult(
            model_name=self.model_name,
            num_train_triplets=len(dataset.train),
            num_val_triplets=len(dataset.val),
            epochs=epochs,
            learning_rate=learning_rate,
            best_val_loss=best_val_loss,
            final_train_loss=0.0,  # CrossEncoder.fit does not expose per-step train loss
            training_duration_seconds=round(duration, 2),
            output_path=str(output_path),
            metrics_history=metrics_history,
        )


def _freeze_lower_layers(hf_model: Any, trainable_layers: int | None) -> tuple[int, int]:
    """Freeze the encoder except its top `trainable_layers` layers; returns (trainable, total)."""
    if trainable_layers is not None:
        base = getattr(hf_model, hf_model.base_model_prefix)
        layers = base.encoder.layer
        if not 0 < trainable_layers <= len(layers):
            raise ValueError(f"trainable_layers must be in 1..{len(layers)}")
        for param in base.parameters():
            param.requires_grad = False
        for layer in layers[-trainable_layers:]:
            for param in layer.parameters():
                param.requires_grad = True
    params = list(hf_model.parameters())
    return sum(p.numel() for p in params if p.requires_grad), sum(p.numel() for p in params)


def _detect_device() -> str:
    """Return 'cuda' if a CUDA GPU is available, else 'cpu'."""
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
