"""Reciprocal Rank Fusion (RRF) for combining multi-channel retrieval rankings."""

from __future__ import annotations

from typing import TYPE_CHECKING

from gridsight.domain.models import MatchType

if TYPE_CHECKING:
    from collections.abc import Sequence

    from gridsight.domain.models import RetrievedElement

DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[RetrievedElement]],
    weights: Sequence[float] | None = None,
    k: int = DEFAULT_RRF_K,
    limit: int | None = None,
) -> list[RetrievedElement]:
    """Fuse multiple ranked lists of RetrievedElement using Reciprocal Rank Fusion (RRF).

    Formula:
        RRF_score(d) = sum_{channel i} ( weight_i / (k + rank_{i}(d)) )
    where rank_{i}(d) is 1-based (rank 1 for top element).

    Deduplication:
        Unique elements are keyed by element_id. When an element appears in multiple
        channels, its RRF score accumulates contributions from all channels.
        Base attributes are inherited from the first/highest occurrence, with
        matched channels tracked in structured_data["matched_channels"].

    Args:
        ranked_lists: Sequences of candidate lists (each pre-sorted in descending relevance).
        weights: Optional channel weights corresponding to ranked_lists (default 1.0 each).
        k: RRF smoothing constant (default 60 per blueprint).
        limit: Optional maximum number of fused candidates to return.

    Returns:
        Deduplicated list of RetrievedElement sorted by descending RRF score.
    """
    if not ranked_lists:
        return []

    num_channels = len(ranked_lists)
    channel_weights = list(weights) if weights is not None else [1.0] * num_channels
    if len(channel_weights) != num_channels:
        raise ValueError(
            f"Weights length ({len(channel_weights)}) must match ranked_lists length ({num_channels})"
        )

    # Accumulate scores and track representative elements
    scores: dict[str, float] = {}
    best_elements: dict[str, RetrievedElement] = {}
    matched_channels: dict[str, list[str]] = {}
    seen_hashes: dict[tuple[str, str], str] = {}

    for ch_idx, candidates in enumerate(ranked_lists):
        w = channel_weights[ch_idx]
        for rank_0, cand in enumerate(candidates):
            if not cand.content_text.strip() and not cand.minio_asset_key:
                continue

            # Deduplicate identical content hashes within the same non-visual element type
            eid = cand.element_id
            if cand.content_hash_sha256 and not cand.minio_asset_key:
                hash_key = (cand.element_type.value, cand.content_hash_sha256)
                eid = seen_hashes.setdefault(hash_key, eid)

            rank_1 = rank_0 + 1
            rrf_contribution = w / (k + rank_1)

            scores[eid] = scores.get(eid, 0.0) + rrf_contribution

            if eid not in matched_channels:
                matched_channels[eid] = []
            ch_name = cand.match_type.value
            if ch_name not in matched_channels[eid]:
                matched_channels[eid].append(ch_name)

            if eid not in best_elements:
                best_elements[eid] = cand

    if not scores:
        return []

    # Sort candidates by descending RRF score, breaking ties by page_number and element_id
    sorted_eids = sorted(
        scores.keys(),
        key=lambda eid: (-scores[eid], best_elements[eid].page_number, eid),
    )

    if limit is not None:
        sorted_eids = sorted_eids[:limit]

    fused_results: list[RetrievedElement] = []
    for eid in sorted_eids:
        base = best_elements[eid]
        merged_structured = dict(base.structured_data)
        merged_structured["matched_channels"] = matched_channels[eid]
        merged_structured["rrf_score"] = scores[eid]

        fused_cand = base.model_copy(
            update={
                "score": scores[eid],
                "match_type": MatchType.HYBRID,
                "structured_data": merged_structured,
            }
        )
        fused_results.append(fused_cand)

    return fused_results
