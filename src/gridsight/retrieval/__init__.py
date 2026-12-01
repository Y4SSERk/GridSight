"""GridSight hybrid multimodal retrieval, fusion, reranking, and citation verification."""

from __future__ import annotations

from gridsight.retrieval.citation import (
    CitationReport,
    CitationVerificationResult,
    CitationVerifier,
    ParsedCitation,
    format_untrusted_context,
    parse_citations,
)
from gridsight.retrieval.fusion import reciprocal_rank_fusion
from gridsight.retrieval.reranker import (
    RerankerService,
    SentenceTransformerRerankerService,
    get_reranker_service,
)
from gridsight.retrieval.service import RetrievalService

__all__ = [
    "CitationReport",
    "CitationVerificationResult",
    "CitationVerifier",
    "ParsedCitation",
    "RerankerService",
    "RetrievalService",
    "SentenceTransformerRerankerService",
    "format_untrusted_context",
    "get_reranker_service",
    "parse_citations",
    "reciprocal_rank_fusion",
]
