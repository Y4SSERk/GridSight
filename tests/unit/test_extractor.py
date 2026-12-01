"""Unit tests for PDFExtractor."""

from __future__ import annotations

import pymupdf
import pytest

from gridsight.domain.models import ElementType
from gridsight.ingestion.extractor import PDFExtractor


@pytest.mark.unit
def test_is_header_or_footer() -> None:
    extractor = PDFExtractor()
    assert (
        extractor._is_header_or_footer(
            "PV-DOC-001 | GridSight | Manuel pedagogique fictif\nPage 5", 5
        )
        is True
    )
    assert extractor._is_header_or_footer("Page 5", 5) is True
    assert extractor._is_header_or_footer("5", 5) is True
    assert (
        extractor._is_header_or_footer("Normal text on page 5 describing controllers", 5) is False
    )


@pytest.mark.unit
def test_extract_from_synthetic_pdf(tmp_path) -> None:
    """Test PDF extraction on a dynamically created PDF document."""
    pdf_path = tmp_path / "test_doc.pdf"
    doc = pymupdf.open()

    # Page 1: Regular text paragraph
    page1 = doc.new_page()
    page1.insert_text(
        (50, 50), "Chapitre 1: Introduction au PV-SITE 01.\nCe simulateur permet l'apprentissage."
    )

    # Page 2: Low-text page (triggering fallback)
    page2 = doc.new_page()
    page2.insert_text((50, 50), "Page 2")

    doc.save(str(pdf_path))
    doc.close()

    extractor = PDFExtractor(low_text_threshold=20)
    chunks = extractor.extract(pdf_path)

    assert len(chunks) >= 2
    types = [c.element_type for c in chunks]
    assert ElementType.TEXT_PARA in types
    assert ElementType.OCR_PAGE in types


@pytest.mark.unit
def test_figure_classification_on_manual() -> None:
    """Verify that the extractor correctly classifies technical diagrams vs cover illustration."""
    from pathlib import Path

    pdf_path = Path("data/knowledge_base/source_pdfs/iea_el_imaging_2018.pdf")
    if not pdf_path.exists():
        pytest.skip("Knowledge-base PDF not placed yet")

    extractor = PDFExtractor()
    chunks = extractor.extract(pdf_path)

    figures = [c for c in chunks if c.element_type == ElementType.FIGURE]
    assert len(figures) == 6

    # Page 1 must be classified as non-technical cover illustration
    cover_figs = [f for f in figures if f.page_number == 1]
    assert len(cover_figs) == 1
    assert cover_figs[0].structured_data["is_technical_diagram"] is False
    assert cover_figs[0].structured_data["image_kind"] == "cover_illustration"

    # Pages 2-6 must be classified as technical diagrams FIG-01 through FIG-05
    tech_figs = [f for f in figures if f.page_number > 1]
    assert len(tech_figs) == 5
    tech_ids = {f.element_id for f in tech_figs}
    assert tech_ids == {"FIG-01", "FIG-02", "FIG-03", "FIG-04", "FIG-05"}
    for tf in tech_figs:
        assert tf.structured_data["is_technical_diagram"] is True
        assert tf.structured_data["image_kind"] == "technical_diagram"
        assert len(tf.caption or "") > 10


@pytest.mark.unit
def test_table_rows_carry_their_heading() -> None:
    """A row read alone keeps its context: it is prefixed with its sub-heading."""
    from pathlib import Path

    pdf_path = Path("data/knowledge_base/source_pdfs/iea_el_imaging_2018.pdf")
    if not pdf_path.exists():
        pytest.skip("Knowledge-base PDF not placed yet")

    rows = {
        c.element_id: c
        for c in PDFExtractor().extract(pdf_path)
        if c.element_type == ElementType.TABLE_ROW
    }
    ticket_field = rows["P07-TAB02-R02"]
    assert ticket_field.structured_data["table_title"] == "Exemple de ticket a preparer"
    assert ticket_field.content_text.startswith("Exemple de ticket a preparer — Champ: Titre")
    # Section titles are too broad to prefix rows with: the alarm table keeps its plain rows.
    assert rows["P05-TAB01-R01"].structured_data["table_title"] == ""
    assert rows["P05-TAB01-R01"].content_text.startswith("Code: AL-01")
