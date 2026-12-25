"""OCR of scanned pages: real text when Tesseract is available, flagged placeholder otherwise."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING
from unittest.mock import MagicMock
from uuid import uuid4

import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from gridsight.domain.models import ElementType
from gridsight.ingestion import extractor as extractor_mod
from gridsight.ingestion.extractor import PDFExtractor, find_tessdata
from gridsight.ingestion.pipeline import DocumentIngestionPipeline, _pixel_digest

if TYPE_CHECKING:
    from pathlib import Path

SCAN_LINES = ["ALARM AL-07: FAN OF INV-03 FAULTY", "REPLACE THE FAN OF INV-03"]


def _scanned_pdf(tmp_path: Path) -> Path:
    """A PDF whose page 2 is an image of text (no text layer), like a scanned page."""
    img = Image.new("RGB", (1700, 600), "white")
    draw = ImageDraw.Draw(img)
    try:
        font: ImageFont.ImageFont | ImageFont.FreeTypeFont = ImageFont.truetype("arial.ttf", 56)
    except OSError:
        font = ImageFont.load_default(size=56)
    for i, line in enumerate(SCAN_LINES):
        draw.text((60, 80 + i * 160), line, fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    doc = pymupdf.open()
    doc.new_page().insert_text(
        (50, 50), "Chapter 1: overview of the PV-SITE 01 plant and its maintenance."
    )
    page = doc.new_page()
    page.insert_image(pymupdf.Rect(30, 30, 565, 220), stream=buf.getvalue())
    path = tmp_path / "scan.pdf"
    doc.save(str(path))
    doc.close()
    return path


def _ocr_chunks(chunks: list) -> list:  # type: ignore[type-arg]
    return [c for c in chunks if c.element_type == ElementType.OCR_PAGE]


def test_scanned_page_without_tesseract_is_flagged_not_invented(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(extractor_mod, "find_tessdata", lambda: None)
    chunks = _ocr_chunks(PDFExtractor().extract(_scanned_pdf(tmp_path)))
    assert len(chunks) == 1
    assert chunks[0].element_id == "P02-OCR-01"
    assert chunks[0].structured_data["ocr_status"] == "unavailable"
    assert chunks[0].content_text.startswith("[UNREADABLE_SCANNED_PAGE]")
    assert chunks[0].image_bytes  # the scan itself is kept for display


def test_ocr_blocks_become_citable_elements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    blocks = [(SCAN_LINES[0], [0.0, 0.0, 1.0, 1.0]), (SCAN_LINES[1], [0.0, 2.0, 1.0, 3.0])]
    monkeypatch.setattr(PDFExtractor, "_ocr_blocks", lambda self, page: blocks)
    chunks = _ocr_chunks(PDFExtractor().extract(_scanned_pdf(tmp_path)))
    assert [c.element_id for c in chunks] == ["P02-OCR-01", "P02-OCR-02"]
    assert [c.content_text for c in chunks] == SCAN_LINES
    assert all(c.structured_data["ocr_status"] == "ok" for c in chunks)
    assert chunks[0].image_bytes and chunks[1].image_bytes is None


def test_ocr_failure_falls_back_to_placeholder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(self: PDFExtractor, page: pymupdf.Page) -> None:
        raise RuntimeError("language pack missing")

    monkeypatch.setattr(PDFExtractor, "_ocr_blocks", boom)
    chunks = _ocr_chunks(PDFExtractor().extract(_scanned_pdf(tmp_path)))
    assert [c.structured_data["ocr_status"] for c in chunks] == ["no_text"]


def test_ingestion_report_warns_about_scanned_pages_without_ocr() -> None:
    pipeline = DocumentIngestionPipeline(
        settings=MagicMock(ocr_languages="eng"),
        postgres=MagicMock(),
        minio=MagicMock(),
        qdrant=MagicMock(),
        embedder=MagicMock(model_id="test"),
    )
    pipeline.postgres.count_elements_by_revision.return_value = 1
    pipeline.qdrant.count_revision_points.side_effect = [1, 0]
    chunk = MagicMock(page_number=4, structured_data={"ocr_status": "unavailable"})
    report = pipeline._validate_ingestion(uuid4(), [chunk], "originals/x.pdf")
    assert report.is_valid is True
    assert report.warnings == [
        "Scanned page(s) [4] not indexed as text: Tesseract OCR is not installed"
    ]


@pytest.mark.skipif(find_tessdata() is None, reason="Tesseract OCR is not installed")
def test_real_tesseract_reads_a_scanned_page(tmp_path: Path) -> None:
    chunks = _ocr_chunks(PDFExtractor(ocr_languages="eng").extract(_scanned_pdf(tmp_path)))
    text = " ".join(c.content_text for c in chunks).upper()
    assert all(c.structured_data["ocr_status"] == "ok" for c in chunks)
    assert "AL-07" in text
    assert "INV-03" in text


def test_pixel_digest_ignores_png_compression() -> None:
    """The same figure has different PNG bytes on Windows and Linux, but one identity."""
    image = Image.effect_noise((64, 48), 40).convert("RGB")
    fast, small, other = io.BytesIO(), io.BytesIO(), io.BytesIO()
    image.save(fast, "PNG", compress_level=1)
    image.save(small, "PNG", compress_level=9)
    image.rotate(180).save(other, "PNG")
    assert fast.getvalue() != small.getvalue()
    assert _pixel_digest(fast.getvalue()) == _pixel_digest(small.getvalue())
    assert _pixel_digest(fast.getvalue()) != _pixel_digest(other.getvalue())
