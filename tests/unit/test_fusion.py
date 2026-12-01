"""Unit tests for Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import hashlib
from uuid import uuid4

import pytest

from gridsight.domain.models import ElementType, MatchType, RetrievedElement
from gridsight.retrieval.fusion import reciprocal_rank_fusion


def _make_candidate(
    element_id: str,
    page: int = 1,
    score: float = 1.0,
    match_type: MatchType = MatchType.FTS,
    content_hash: str | None = None,
) -> RetrievedElement:
    chash = content_hash or hashlib.sha256(f"Content for {element_id}".encode()).hexdigest()
    return RetrievedElement(
        element_id=element_id,
        revision_id=uuid4(),
        document_id="PV-DOC-001",
        page_number=page,
        content_text=f"Content for {element_id}",
        element_type=ElementType.TEXT_PARA,
        score=score,
        match_type=match_type,
        content_hash_sha256=chash,
        access_groups=["default", "technicians"],
    )


def test_rrf_empty_inputs_returns_empty():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []


def test_rrf_mismatched_weights_raises_error():
    c1 = [_make_candidate("P01-PARA-01")]
    c2 = [_make_candidate("P01-PARA-02")]
    with pytest.raises(ValueError, match="Weights length"):
        reciprocal_rank_fusion([c1, c2], weights=[1.0])


def test_rrf_single_channel_preserves_order():
    c1 = _make_candidate("E1", score=0.9)
    c2 = _make_candidate("E2", score=0.8)
    c3 = _make_candidate("E3", score=0.7)

    fused = reciprocal_rank_fusion([[c1, c2, c3]], k=60)
    assert len(fused) == 3
    assert [f.element_id for f in fused] == ["E1", "E2", "E3"]
    # Check RRF scores: 1/(60+1), 1/(60+2), 1/(60+3)
    assert fused[0].score == pytest.approx(1.0 / 61)
    assert fused[1].score == pytest.approx(1.0 / 62)
    assert fused[2].score == pytest.approx(1.0 / 63)
    assert fused[0].match_type == MatchType.HYBRID


def test_rrf_multi_channel_deduplication_and_boost():
    # E1 appears in channel 1 (rank 1) and channel 2 (rank 1)
    # E2 appears only in channel 1 (rank 2)
    # E3 appears only in channel 2 (rank 2)
    ch1 = [
        _make_candidate("E1", match_type=MatchType.FTS),
        _make_candidate("E2", match_type=MatchType.FTS),
    ]
    ch2 = [
        _make_candidate("E1", match_type=MatchType.DENSE_TEXT),
        _make_candidate("E3", match_type=MatchType.DENSE_TEXT),
    ]

    fused = reciprocal_rank_fusion([ch1, ch2], k=60)
    assert len(fused) == 3
    # E1 has 2 contributions: 1/61 + 1/61
    assert fused[0].element_id == "E1"
    expected_e1_score = (1.0 / 61) + (1.0 / 61)
    assert fused[0].score == pytest.approx(expected_e1_score)

    # Matched channels tracked in structured_data
    assert set(fused[0].structured_data["matched_channels"]) == {"fts", "dense_text"}
    assert fused[1].structured_data["matched_channels"] in [["fts"], ["dense_text"]]


def test_rrf_channel_weights_influence_ranking():
    # E_lexical rank 1 in channel 1 (weight 1.0)
    # E_exact rank 1 in channel 2 (weight 2.0)
    ch_lex = [_make_candidate("E_LEX")]
    ch_exact = [_make_candidate("E_EXACT")]

    fused = reciprocal_rank_fusion([ch_lex, ch_exact], weights=[1.0, 2.0], k=60)
    # E_EXACT should be first because 2.0/61 > 1.0/61
    assert fused[0].element_id == "E_EXACT"
    assert fused[1].element_id == "E_LEX"
    assert fused[0].score == pytest.approx(2.0 / 61)
    assert fused[1].score == pytest.approx(1.0 / 61)


def test_rrf_limit_truncation():
    candidates = [_make_candidate(f"E{i}") for i in range(10)]
    fused = reciprocal_rank_fusion([candidates], limit=3)
    assert len(fused) == 3
    assert [f.element_id for f in fused] == ["E0", "E1", "E2"]
