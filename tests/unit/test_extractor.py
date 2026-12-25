"""Unit tests for PDFExtractor."""

from __future__ import annotations

import pymupdf
import pytest

from gridsight.domain.models import ElementType, ExtractedChunk
from gridsight.ingestion.extractor import PDFExtractor, example_captions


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
        (50, 50), "Chapter 1: Introduction to PV-SITE 01.\nThis guide covers field maintenance."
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


def _png() -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (40, 30), (90, 120, 200)).save(buf, format="PNG")
    return buf.getvalue()


def _figure_page_pdf(tmp_path, text: str, page_number: int = 2):
    """A PDF whose page `page_number` holds one image and `text` below it."""
    pdf_path = tmp_path / "figure.pdf"
    doc = pymupdf.open()
    for n in range(1, page_number + 1):
        page = doc.new_page()
        if n == page_number:
            page.insert_image(pymupdf.Rect(50, 50, 250, 200), stream=_png())
            page.insert_text((50, 230), text)
            # Enough body text that the page is not taken for a scanned one.
            page.insert_text(
                (50, 280), "Electroluminescence imaging reveals cell cracks and inactive areas."
            )
        else:
            page.insert_text((50, 50), "Introduction to electroluminescence field inspection.")
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("Figure 2-1: EL image of a module with cracked cells", "Figure 2-1"),
        ("Figure 3. Safety categories of PV failures", "Figure 3"),
        ("Figure 1-1 The required time for the inspection of PV modules", "Figure 1-1"),
        ("Fig. 4 - Potential induced degradation pattern", "Fig. 4"),
    ],
)
def test_published_figure_caption_marks_a_technical_figure(tmp_path, text, label) -> None:
    """IEA-style captions ("Figure 2-1: ...") make a technical figure, searchable by photo."""
    chunks = PDFExtractor().extract(_figure_page_pdf(tmp_path, text))
    (fig,) = [c for c in chunks if c.element_type == ElementType.FIGURE]
    assert fig.structured_data["is_technical_diagram"] is True
    assert fig.structured_data["image_kind"] == "technical_diagram"
    assert fig.structured_data["figure_label"] == label
    assert fig.caption.startswith(label)
    # Figure numbers repeat across a report: the ID stays page-based, hence unique.
    assert fig.element_id == "FIG-P02"


@pytest.mark.unit
@pytest.mark.parametrize(
    "text",
    [
        "Figure 2, which also shows the detection time, is discussed below.",
        "Figure 2 shows the timeline from fault to resolution.",
        "A photograph of the inspection team on site.",
    ],
)
def test_figure_mention_is_not_a_caption(tmp_path, text) -> None:
    """Running text that merely mentions a figure leaves the image an illustration."""
    chunks = PDFExtractor().extract(_figure_page_pdf(tmp_path, text))
    (fig,) = [c for c in chunks if c.element_type == ElementType.FIGURE]
    assert fig.structured_data["is_technical_diagram"] is False
    assert fig.structured_data["image_kind"] == "illustration"
    assert fig.structured_data["figure_label"] == ""


@pytest.mark.unit
def test_gridsight_fig_label_still_recognised(tmp_path) -> None:
    chunks = PDFExtractor().extract(
        _figure_page_pdf(tmp_path, "FIG-04 : String wiring diagram of the inverter")
    )
    (fig,) = [c for c in chunks if c.element_type == ElementType.FIGURE]
    assert fig.element_id == "FIG-04"
    assert fig.structured_data["is_technical_diagram"] is True
    assert fig.caption.startswith("FIG-04")


def _photo_sheet_pdf(tmp_path, *, labels: bool = True):
    """An IEA-style "Examples" sheet: two rows of photos, captions under them, rating icons."""
    import io

    from PIL import Image

    pdf_path = tmp_path / "sheet.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((40, 40), "EXAMPLES (page1)")

    def photo(x0: float, y0: float, x1: float, y1: float, shade: int) -> None:
        buf = io.BytesIO()
        Image.new("RGB", (60, 40), (shade, 60, 90)).save(buf, format="PNG")
        rect = pymupdf.Rect(x0, y0, x1, y1)
        page.insert_image(rect, stream=buf.getvalue(), keep_proportion=False)

    if labels:
        page.insert_text((40, 90), "Examples")
        page.insert_text((40, 103), "1-2")
    photo(105, 80, 255, 220, 10)
    photo(260, 80, 410, 220, 20)
    page.insert_text((300, 120), "65")  # a value printed over the photo, not a caption
    page.insert_text((110, 240), "Zoom of a snail track with delami-", fontsize=8)
    page.insert_text((110, 253), "nation of the encapsulant.", fontsize=8)
    # A justified caption: its widely spaced words must not become separate captions.
    page.insert_text((265, 240), "Weathered", fontsize=8)
    page.insert_text((345, 240), "connector.", fontsize=8)
    page.insert_text((40, 285), "Severity")
    photo(110, 272, 130, 290, 30)  # rating icon

    if labels:
        page.insert_text((40, 330), "Example 3")
    # Its box starts in the row above, as a clipped image's does.
    photo(105, 200, 410, 480, 40)
    page.insert_text((110, 500), "Burn mark on the backsheet.")
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


@pytest.mark.unit
def test_example_photos_get_the_caption_under_them(tmp_path) -> None:
    """Fact-sheet photos ("Examples 1-3") are technical figures; the rating icons are not."""
    chunks = PDFExtractor().extract(_photo_sheet_pdf(tmp_path))
    figures = [c for c in chunks if c.element_type == ElementType.FIGURE]
    technical = [f for f in figures if f.structured_data["is_technical_diagram"]]
    assert {f.caption for f in technical} == {
        "Examples 1-2: Zoom of a snail track with delamination of the encapsulant.",
        "Examples 1-2: Weathered connector.",
        "Example 3: Burn mark on the backsheet.",
    }
    assert {f.structured_data["figure_label"] for f in technical} == {"Examples 1-2", "Example 3"}
    assert all(f.content_text.endswith(f.caption) for f in technical)
    (icon,) = [f for f in figures if f not in technical]
    assert icon.structured_data["image_kind"] != "technical_diagram"
    assert not icon.caption
    assert len({f.element_id for f in figures}) == len(figures) == 4


@pytest.mark.unit
def test_photos_without_example_labels_stay_illustrations(tmp_path) -> None:
    """Text under a photo is not taken for a caption unless the row is labelled "Examples"."""
    chunks = PDFExtractor().extract(_photo_sheet_pdf(tmp_path, labels=False))
    figures = [c for c in chunks if c.element_type == ElementType.FIGURE]
    assert figures
    assert not any(f.structured_data["is_technical_diagram"] for f in figures)


@pytest.mark.unit
def test_example_captions_on_iea_fact_sheets() -> None:
    """On the real fact sheets, nearly every photo is captioned, each with its own text."""
    from pathlib import Path

    pdf_path = Path("data/knowledge_base/source_pdfs/iea_pv_failure_fact_sheets_2025.pdf")
    if not pdf_path.exists():
        pytest.skip("Knowledge-base PDF not placed yet")
    with pymupdf.open(str(pdf_path)) as doc:
        by_page = {n: {c for _, c in example_captions(doc[n - 1]).values()} for n in (32, 40, 66)}
        assert sum(len(example_captions(page)) for page in doc) >= 200
    burn, pid, connectors = by_page[32], by_page[40], by_page[66]
    assert "Examples 1-3: Burn mark at the backsheet with cracked backsheet [Sinclair17]." in burn
    # "Isc bias" and "Rear" are printed over these images: they are not captions.
    assert len(pid) == 2
    assert all(c.startswith("Examples 7-8: PID-s affected") for c in pid)
    # Captions PyMuPDF returns as one block, or word by word, still go to the right photo.
    assert {
        "Examples 1-3: Weathered connector [K\u00f6ntges17].",
        "Examples 1-3: Cracked connector [K\u00f6ntges17].",
        "Examples 1-3: Corroded connector [K\u00f6ntges17].",
    } <= connectors


_EL_REPORT = "data/knowledge_base/source_pdfs/iea_el_imaging_2018.pdf"


@pytest.fixture(scope="module")
def el_report_chunks() -> list[ExtractedChunk]:
    """The IEA EL/IR report, extracted once for every test that reads it (~10 s a pass)."""
    from pathlib import Path

    pdf_path = Path(_EL_REPORT)
    if not pdf_path.exists():
        pytest.skip("Knowledge-base PDF not placed yet")
    return PDFExtractor().extract(pdf_path)


@pytest.mark.unit
def test_figure_classification_on_iea_report(el_report_chunks: list[ExtractedChunk]) -> None:
    """On the IEA EL/IR report, captioned figures are technical and the cover is not."""
    figures = [c for c in el_report_chunks if c.element_type == ElementType.FIGURE]

    cover = [f for f in figures if f.page_number == 1]
    assert cover
    assert all(f.structured_data["image_kind"] == "cover_illustration" for f in cover)

    technical = [f for f in figures if f.structured_data["is_technical_diagram"]]
    # Nearly every figure of the report is captioned: visual search must have them to search.
    assert len(technical) >= 0.8 * len(figures)
    for f in technical:
        assert f.structured_data["figure_label"].startswith(("Figure", "Fig."))
        assert len(f.caption or "") > 10
    assert len({f.element_id for f in figures}) == len(figures)


@pytest.mark.unit
def test_table_rows_carry_their_heading(el_report_chunks: list[ExtractedChunk]) -> None:
    """A row read alone keeps its context: it is prefixed with its sub-heading."""
    rows = {c.element_id: c for c in el_report_chunks if c.element_type == ElementType.TABLE_ROW}
    camera = rows["P27-TAB01-R01"]
    title = camera.structured_data["table_title"]
    assert title.endswith("Camera requirements")
    assert camera.content_text.startswith(f"{title} \u2014 Camera")
    # A table without a sub-heading above it keeps its plain rows.
    assert rows["P28-TAB01-R01"].structured_data["table_title"] == ""
    assert rows["P28-TAB01-R01"].content_text.startswith("Accuracy: Focus")


def test_form_sheet_subject_is_the_row_above_the_running_text() -> None:
    """Fact sheets name their subject once ("Defect | Soiling"): it titles every row."""
    from gridsight.ingestion.extractor import form_sheet_subject

    pad = [None] * 8
    sheet = [
        [None] * 10,
        ["Component", None, "Module", *pad[:6], "PVFS 1-20 vs.01"],
        ["Defect", None, "Soiling", *pad[:7]],
        ["Appearance", None, "Soiling is visible as a deposition of dust " * 3, *pad[:7]],
        ["Detection", None, "VI, IRT", *pad[:7]],
    ]
    assert form_sheet_subject(sheet) == "Soiling"
    # A narrow data table keeps no invented title.
    assert form_sheet_subject([["Code", "Meaning"], ["AL-01", "Overtemperature"]]) == ""
    # No running text in the first rows: not a form sheet.
    assert form_sheet_subject([["A", "B", *pad[:6]], ["C", "D", *pad[:6]]]) == ""
