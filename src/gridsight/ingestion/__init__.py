"""GridSight document ingestion package."""

from __future__ import annotations

from gridsight.ingestion.chunker import DocumentChunker
from gridsight.ingestion.embedder import (
    EmbeddingService,
    SentenceTransformerEmbeddingService,
    get_embedding_service,
)
from gridsight.ingestion.extractor import PDFExtractor
from gridsight.ingestion.pipeline import DocumentIngestionPipeline

__all__ = [
    "DocumentChunker",
    "DocumentIngestionPipeline",
    "EmbeddingService",
    "PDFExtractor",
    "SentenceTransformerEmbeddingService",
    "get_embedding_service",
]
