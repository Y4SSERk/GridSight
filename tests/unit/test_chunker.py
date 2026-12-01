"""Unit tests for DocumentChunker."""

from __future__ import annotations

import pytest

from gridsight.domain.models import ElementType, ExtractedChunk
from gridsight.ingestion.chunker import DocumentChunker


@pytest.mark.unit
def test_clean_text() -> None:
    chunker = DocumentChunker()
    raw = "  Line 1   with   spaces. \n\n\n\n Line 2.  "
    cleaned = chunker._clean_text(raw)
    assert cleaned == "Line 1 with spaces.\n\nLine 2."


@pytest.mark.unit
def test_split_long_paragraph() -> None:
    chunker = DocumentChunker(max_chars_per_chunk=100)
    long_text = (
        "Premiere phrase complete du paragraphe. "
        "Deuxieme phrase qui ajoute des details importants sur le module PV. "
        "Troisieme phrase qui depasse la limite fixee pour le decoupage."
    )
    chunk = ExtractedChunk(
        element_id="P01-PARA-01",
        element_type=ElementType.TEXT_PARA,
        page_number=1,
        content_text=long_text,
        content_hash_sha256="dummy",
    )

    processed = chunker.process([chunk])
    assert len(processed) > 1
    for p in processed:
        assert p.element_id.startswith("P01-PARA-01-")
        assert len(p.content_text) <= 120
        assert p.content_hash_sha256 != "dummy"


@pytest.mark.unit
def test_preserve_tables_and_figures() -> None:
    chunker = DocumentChunker()
    fig_chunk = ExtractedChunk(
        element_id="FIG-01",
        element_type=ElementType.FIGURE,
        page_number=2,
        content_text="Figure FIG-01: Schema",
        content_hash_sha256="hash1",
        image_bytes=b"pngdata",
    )
    tab_chunk = ExtractedChunk(
        element_id="P02-TAB01-R01",
        element_type=ElementType.TABLE_ROW,
        page_number=2,
        content_text="Col1: Val1 | Col2: Val2",
        content_hash_sha256="hash2",
    )

    processed = chunker.process([fig_chunk, tab_chunk])
    assert len(processed) == 2
    assert processed[0].element_id == "FIG-01"
    assert processed[1].element_id == "P02-TAB01-R01"
