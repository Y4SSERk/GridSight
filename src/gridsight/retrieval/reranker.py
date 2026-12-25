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
    """Cross-encoder reranker (BAAI/bge-reranker-v2-m3 by default).

    Accepts a Hugging Face model id or a local directory, so a fine-tuned checkpoint produced
    by RerankerFineTuner loads the same way.
    """

    # Scores are relevance probabilities (sigmoid of a single logit), comparable across
    # queries: RetrievalService may abstain when even the best passage scores too low.
    calibrated = True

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

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        """Relevance probability of each passage for `query`, in input order."""
        if not passages:
            return []
        pairs: list[Any] = [(query, p) for p in passages]
        with model_slot():
            scores: Any = self.model.predict(pairs)
        return [float(s) for s in scores]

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

        scored = sorted(
            zip(raw_scores, candidates, strict=True),
            key=lambda pair: (-pair[0], pair[1].page_number, pair[1].element_id),
        )
        return _as_reranked(scored[:top_k])


def active_reranker_name(cfg: Settings) -> str:
    """The promoted fine-tuned checkpoint's path when there is one, else the pretrained name."""
    finetuned = Path(cfg.finetuned_reranker_path)
    return str(finetuned) if (finetuned / "config.json").is_file() else cfg.reranker_model


def get_reranker_service(settings: Settings | None = None) -> RerankerService:
    """Shared reranker: a promoted fine-tuned checkpoint when there is one, else pretrained.

    A checkpoint promoted by the adapter import or `gridsight finetune-reranker` (it beat the
    pretrained model on the held-out test questions) replaces the pretrained reranker.
    """
    cfg = settings or get_settings()
    name = active_reranker_name(cfg)
    if name != cfg.reranker_model:
        logger.info("Using fine-tuned reranker from %s", name)
        return _shared_reranker(name, "", cfg.reranker_max_length)
    return _shared_reranker(cfg.reranker_model, cfg.reranker_revision, cfg.reranker_max_length)


@lru_cache(maxsize=2)
def _shared_reranker(
    model_name: str, revision: str, max_length: int = 512
) -> SentenceTransformerRerankerService:
    """One loaded cross-encoder per model (and pinned commit) per process."""
    return SentenceTransformerRerankerService(model_name, max_length=max_length, revision=revision)
