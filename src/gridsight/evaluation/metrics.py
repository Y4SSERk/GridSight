"""Standard ranking metrics (binary relevance), shared by the evaluation harness and ablation."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence


def first_relevant_rank(ranked_ids: Sequence[str], relevant: Collection[str]) -> int:
    """1-based rank of the first relevant item, 0 if none is retrieved."""
    return next((i + 1 for i, eid in enumerate(ranked_ids) if eid in relevant), 0)


def recall_at_k(ranked_ids: Sequence[str], relevant: Collection[str], k: int) -> float:
    """Fraction of relevant items found in the top-k."""
    if not relevant:
        return 0.0
    return len(set(ranked_ids[:k]) & set(relevant)) / len(relevant)


def reciprocal_rank_at_k(ranked_ids: Sequence[str], relevant: Collection[str], k: int) -> float:
    rank = first_relevant_rank(ranked_ids[:k], relevant)
    return 1.0 / rank if rank else 0.0


def ndcg_at_k(ranked_ids: Sequence[str], relevant: Collection[str], k: int) -> float:
    """Normalized DCG with binary gains; IDCG places all relevant items first."""
    if not relevant:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 2) for i, eid in enumerate(ranked_ids[:k]) if eid in relevant)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / idcg if idcg else 0.0
