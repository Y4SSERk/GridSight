"""Cross-encoder reranking (BGE Reranker v2 M3, or a promoted fine-tuned checkpoint)."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from gridsight.config import Settings, get_settings
from gridsight.domain.models import MatchType, RetrievedElement
from gridsight.inference import model_slot, raise_if_cancelled

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

# Pairs scored per model call: small enough that a stop is noticed within about a second.
_RERANK_CHUNK = 4


class RerankerService(Protocol):
    """Protocol for scoring (query, candidate) pairs and selecting top passages."""

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedElement],
        top_k: int = 3,
    ) -> list[RetrievedElement]:
        """Score (query, passage) pairs and return top_k candidates sorted by relevance."""
        ...


def _as_reranked(scored: list[tuple[float, RetrievedElement]]) -> list[RetrievedElement]:
    """Return copies of candidates carrying their rerank score and provenance of the old score."""
    return [
        cand.model_copy(
            update={
                "score": score,
                "match_type": MatchType.RERANKED,
                "structured_data": {
                    **cand.structured_data,
                    "original_score": cand.score,
                    "rerank_score": score,
                },
            }
        )
        for score, cand in scored
    ]


class NoOpRerankerService:
    """Pass-through reranker preserving candidate order (pure RRF baseline).

    Used for ablation baseline evaluations where no reranking is applied,
    preserving the exact rank order returned by Reciprocal Rank Fusion.
    """

    def rerank(
        self,
        query: str,  # noqa: ARG002 - same signature as the real reranker (called by keyword)
        candidates: list[RetrievedElement],
        top_k: int = 3,
    ) -> list[RetrievedElement]:
        """Return the top_k candidates in their existing fusion order without rescoring."""
        return candidates[:top_k]


class SentenceTransformerRerankerService:
    """Production cross-encoder reranker using BAAI/bge-reranker-v2-m3.

    Accepts either a HuggingFace model id or a local directory path so that
    a fine-tuned checkpoint produced by RerankerFineTuner can be loaded directly.
    """

    def __init__(
        self,
        model_name_or_path: str = "BAAI/bge-reranker-v2-m3",
        max_length: int = 512,
        revision: str = "",
    ) -> None:
        self.model_name_or_path = model_name_or_path
        # Pinned Hugging Face commit (ignored for a local checkpoint directory).
        self.revision = revision or None
        # Tokens per (query, passage) pair. bge-reranker-v2-m3 accepts up to 8192, but CPU cost
        # grows with length and chunks are capped at 1500 characters (~400-500 tokens).
        self.max_length = max_length
        self._model: CrossEncoder | None = None

    @property
    def model(self) -> CrossEncoder:
        """Lazy load the CrossEncoder model."""
        with model_slot():
            if self._model is None:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(
                    self.model_name_or_path, max_length=self.max_length, revision=self.revision
                )
            return self._model

    def warm_up(self) -> None:
        """Load the cross-encoder now instead of on the first query."""
        _ = self.model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedElement],
        top_k: int = 3,
    ) -> list[RetrievedElement]:
        """Rerank candidates using cross-encoder inference."""
        if not candidates:
            return []

        # (query, passage) pairs; typed loosely because sentence-transformers 5 annotates
        # predict() with a broad invariant union that a list of str tuples cannot match.
        pairs: list[Any] = [(query, cand.content_text) for cand in candidates]
        model = self.model
        # Scored a few pairs at a time (same scores): on CPU the whole list can take tens of
        # seconds, and a stopped request must not wait for all of it. Pairs of similar length
        # go in the same call: each call is padded to its longest pair, and padding is masked
        # out of the scores, so grouping by length only removes wasted compute.
        order = sorted(range(len(pairs)), key=lambda i: len(candidates[i].content_text))
        raw_scores: list[float] = [0.0] * len(pairs)
        for start in range(0, len(order), _RERANK_CHUNK):
            raise_if_cancelled()
            batch = order[start : start + _RERANK_CHUNK]
            with model_slot():
                chunk: Any = model.predict([pairs[i] for i in batch])
            for i, score in zip(batch, chunk, strict=True):
                raw_scores[i] = float(score)

        scored: list[tuple[float, RetrievedElement]] = []
        for idx, cand in enumerate(candidates):
            scored.append((raw_scores[idx], cand))

        scored.sort(key=lambda pair: (-pair[0], pair[1].page_number, pair[1].element_id))
        top_candidates = scored[:top_k]

        return _as_reranked(top_candidates)


class FineTunedRerankerService:
    """Cross-encoder reranker that loads a fine-tuned checkpoint from a local path.

    Wraps SentenceTransformerRerankerService with graceful fallback: if the
    checkpoint directory does not exist or cannot be loaded, the service falls
    back to the pretrained base model and logs a warning.
    """

    def __init__(
        self,
        checkpoint_path: str,
        fallback_model: str = "BAAI/bge-reranker-v2-m3",
        strict: bool = False,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.fallback_model = fallback_model
        self.strict = strict
        self.is_fallback: bool = False
        self._delegate: SentenceTransformerRerankerService | None = None

    @property
    def delegate(self) -> SentenceTransformerRerankerService:
        """Return the underlying reranker, loading the checkpoint or falling back."""
        if self._delegate is None:
            path = Path(self.checkpoint_path)
            if path.exists() and any(path.iterdir()):
                logger.info("FineTunedRerankerService: loading checkpoint from %s", path)
                try:
                    self._delegate = SentenceTransformerRerankerService(str(path))
                    # Trigger load to surface errors early
                    _ = self._delegate.model
                    self.is_fallback = False
                except Exception as exc:
                    if self.strict:
                        raise RuntimeError(
                            f"FineTunedRerankerService: failed to load checkpoint at '{path}': {exc}"
                        ) from exc
                    logger.warning(
                        "FineTunedRerankerService: failed to load checkpoint %s (%s). "
                        "Falling back to pretrained %s.",
                        path,
                        exc,
                        self.fallback_model,
                    )
                    self._delegate = SentenceTransformerRerankerService(self.fallback_model)
                    self.is_fallback = True
            else:
                if self.strict:
                    raise FileNotFoundError(
                        f"FineTunedRerankerService: checkpoint path '{path}' does not exist or is empty."
                    )
                logger.warning(
                    "FineTunedRerankerService: checkpoint path %s not found or empty. "
                    "Falling back to pretrained %s.",
                    path,
                    self.fallback_model,
                )
                self._delegate = SentenceTransformerRerankerService(self.fallback_model)
                self.is_fallback = True
        return self._delegate

    def warm_up(self) -> None:
        """Load the checkpoint (or the fallback) now instead of on the first query."""
        self.delegate.warm_up()

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedElement],
        top_k: int = 3,
    ) -> list[RetrievedElement]:
        """Rerank using fine-tuned checkpoint (or pretrained fallback)."""
        return self.delegate.rerank(query, candidates, top_k)


def get_reranker_service(
    settings: Settings | None = None,
    checkpoint_path: str | None = None,
) -> RerankerService:
    """Shared reranker: an explicit checkpoint, else a promoted fine-tuned one, else pretrained.

    `checkpoint_path` returns a FineTunedRerankerService (falls back to the pretrained model
    if the checkpoint cannot be loaded).
    """
    cfg = settings or get_settings()
    if checkpoint_path:
        return FineTunedRerankerService(
            checkpoint_path=checkpoint_path, fallback_model=cfg.reranker_model
        )
    # A checkpoint promoted by `gridsight finetune-reranker` (it beat the pretrained model on
    # the held-out ablation) replaces the pretrained reranker.
    finetuned = Path(cfg.finetuned_reranker_path)
    if (finetuned / "config.json").is_file():
        logger.info("Using fine-tuned reranker from %s", finetuned)
        return _shared_reranker(str(finetuned), "")
    return _shared_reranker(cfg.reranker_model, cfg.reranker_revision)


@lru_cache(maxsize=2)
def _shared_reranker(model_name: str, revision: str) -> SentenceTransformerRerankerService:
    """One loaded cross-encoder per model (and pinned commit) per process."""
    return SentenceTransformerRerankerService(model_name, revision=revision)
