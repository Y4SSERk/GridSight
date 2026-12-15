"""PDF document parser extracting text, tables, figures and OCR text with PyMuPDF.

Scanned (image-only) pages are OCR'd with Tesseract through PyMuPDF when Tesseract and its
language data are installed (found via TESSDATA_PREFIX or the `tesseract` binary). Without it,
such pages are kept as a flagged placeholder (`ocr_status: "unavailable"`) that the ingestion
report lists as a warning; their text is never invented.
"""

from __future__ import annotations

import hashlib
import io
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import pymupdf
from PIL import Image

from gridsight.domain.models import ElementType, ExtractedChunk
from gridsight.ingestion.progress import report

logger = logging.getLogger(__name__)
pymupdf.no_recommend_layout()  # silence the optional-package hint printed on every run

MIN_OCR_BLOCK_CHARS = 20  # same floor as DocumentChunker.min_chars_per_chunk
BOLD_FLAG = 16  # PyMuPDF span flag
_HAS_WORD = re.compile(r"[^\W\d_]{3}")  # a heading has a word, not just "1." or "2.3"
# Paragraphs shorter than this get the sub-heading above them as a prefix.
SHORT_PARA_CHARS = 200
SUBHEADING_MAX_RATIO = 1.4  # sub-headings ~1.2x body text; section titles ~1.7x
TABLE_TITLE_MAX_CHARS = 120
# A published figure caption at the start of a line: "Figure 2-1: Example…", "Figure 3. Safety…",
# "Fig. 4 - EL image…", "Figure 1-1 The required…". The caption text must start with a capital,
# which leaves out running text that merely mentions a figure ("Figure 2, which…", "Figure 2
# shows…").
_FIGURE_CAPTION = re.compile(
    r"^[ \t]*((?:Figure|Fig\.)[ \t]*\d+(?:[-.]\d+)*)[ \t]*(?:[:.\u2013-][ \t]*|[ \t]+)(?=[A-Z])",
    re.MULTILINE,
)


@lru_cache(maxsize=1)
def find_tessdata() -> str | None:
    """Tesseract language-data directory, or None when Tesseract is not installed."""
    try:
        return str(pymupdf.get_tessdata())
    except RuntimeError:
        return None


FORM_SHEET_MIN_COLUMNS = 6
_SUBJECT_LABEL_MAX = 20
_SUBJECT_VALUE_MAX = 80
_SUBJECT_SEARCH_ROWS = 6


def form_sheet_subject(rows: list[list[Any]]) -> str:
    """Subject of a form-like table (e.g. an IEA failure fact sheet), used as its title.

    Such sheets lay out label/value pairs on a wide grid with no title above them: the rows
    "Appearance", "Origin", "Mitigation" never name the defect, which only the "Defect | Soiling"
    row near the top does. Without it, a row read alone ("Cleaning by qualified persons is
    recommended when...") cannot be found by a question about soiling. Returns the value of
    the last short label/value row before the first row of running text (a sheet-code row
    such as "Module | PVFS 1-3" may come first; "Detection | EL" comes after the text starts),
    for tables at least FORM_SHEET_MIN_COLUMNS wide; else "" (narrow data tables are left alone).
    """
    if not rows or max(len(r) for r in rows) < FORM_SHEET_MIN_COLUMNS:
        return ""
    subject = ""
    for row in rows[:_SUBJECT_SEARCH_ROWS]:
        cells = [" ".join(str(c).split()) for c in row if c is not None and str(c).strip()]
        if any(len(c) > _SUBJECT_VALUE_MAX for c in cells):
            return subject  # the running text starts: the subject row is above
        if (
            len(cells) == 2
            and len(cells[0]) <= _SUBJECT_LABEL_MAX
            and len(cells[1]) <= _SUBJECT_VALUE_MAX
        ):
            subject = cells[1]
    return ""


def ensure_unique_element_ids(chunks: list[ExtractedChunk]) -> list[ExtractedChunk]:
    """Guarantee element_id uniqueness within a revision.

    Element IDs key both PostgreSQL rows and deterministic Qdrant point IDs, so a collision
    would silently overwrite a vector. Duplicates get a page prefix, then a numeric suffix.
    """
    seen: set[str] = set()
    for chunk in chunks:
        candidate = chunk.element_id
        if candidate in seen:
            candidate = f"P{chunk.page_number:02d}-{chunk.element_id}"
            n = 2
            while candidate in seen:
                candidate = f"P{chunk.page_number:02d}-{chunk.element_id}-{n}"
                n += 1
            chunk.structured_data.setdefault("original_element_id", chunk.element_id)
            chunk.element_id = candidate
        seen.add(candidate)
    return chunks


class PDFExtractor:
    """Extracts structured text paragraphs, table rows, and figures from PDF technical manuals."""

    def __init__(
        self,
        low_text_threshold: int = 50,
        ocr_languages: str = "eng",
        ocr_dpi: int = 300,
    ) -> None:
        self.low_text_threshold = low_text_threshold
        self.ocr_languages = ocr_languages
        self.ocr_dpi = ocr_dpi

    def extract(self, pdf_path: str | Path) -> list[ExtractedChunk]:
        """Extract all searchable elements from the PDF file.

        Returns an ordered list of ExtractedChunk objects with provenance metadata.
        """
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")

        doc = pymupdf.open(str(path))
        chunks: list[ExtractedChunk] = []

        try:
            for page_idx in range(len(doc)):
                page_number = page_idx + 1
                page = doc[page_idx]

                page_chunks = self._process_page(page, page_number)
                chunks.extend(page_chunks)
                report("extracting pages", page_number, len(doc), every=5)
        finally:
            doc.close()

        return ensure_unique_element_ids(chunks)

    def _process_page(self, page: pymupdf.Page, page_number: int) -> list[ExtractedChunk]:
        """Process a single PDF page extracting tables, text blocks, and figures."""
        page_chunks: list[ExtractedChunk] = []
        raw_text = page.get_text().strip()

        # Check for scanned or low-text page
        if len(raw_text) < self.low_text_threshold:
            return self._handle_scanned_page(page, page_number)

        # 1. Extract tables first and record their bounding boxes
        table_rects: list[pymupdf.Rect] = []
        tables = page.find_tables()
        headings = self._headings(page)
        for tab_idx, table in enumerate(tables.tables, start=1):
            rect = pymupdf.Rect(table.bbox)
            table_rects.append(rect)
            # Nearest heading above the table (e.g. "Inverter alarm codes").
            above = [text for y1, text in headings if y1 <= rect.y0 + 1]
            title = above[-1] if above else ""
            table_chunks = self._extract_table_rows(table, page_number, tab_idx, title)
            page_chunks.extend(table_chunks)

        # 2. Extract embedded figures
        fig_chunks = self._extract_figures(page, page_number)
        page_chunks.extend(fig_chunks)

        # 3. Extract text paragraphs outside table areas
        para_chunks = self._extract_paragraphs(page, page_number, table_rects, headings)
        page_chunks.extend(para_chunks)

        return page_chunks

    @staticmethod
    def _heading_above(headings: list[tuple[float, str]], top: float, text: str) -> str:
        """The sub-heading in scope at `top` ("" under a section title or none), unless the
        block is that heading itself."""
        above = [h for y1, h in headings if y1 <= top + 1]
        heading = above[-1] if above else ""
        return "" if " ".join(text.split()).startswith(heading) else heading

    @staticmethod
    def _headings(page: pymupdf.Page) -> list[tuple[float, str]]:
        """Headings of the page, top to bottom, as (bottom y, text).

        Only sub-headings (bold, at most SUBHEADING_MAX_RATIO x the body font size, e.g. "Inverter
        alarm codes") carry a title; section titles (larger) are kept with an empty
        text so they end the scope of the sub-heading above them. A section title is too broad
        to prefix rows with: its words would match every row of the section.
        """
        lines: list[tuple[float, str, float, bool]] = []
        for block in page.get_text("dict").get("blocks", []):
            block_lines: list[tuple[float, str, float, bool]] = []
            for line in block.get("lines", []):
                spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
                if not spans:
                    continue
                text = " ".join("".join(s["text"] for s in spans).split())
                bold = all(int(s.get("flags", 0)) & BOLD_FLAG for s in spans)
                size = max(float(s.get("size", 0.0)) for s in spans)
                block_lines.append((float(line["bbox"][3]), text, size, bold))
            # A heading stands alone: a bold first cell of a table row ("Crack | Cell area cut
            # off | Count cells") shares its block with regular text and is not one.
            whole_block_bold = all(bold for _, _, _, bold in block_lines)
            lines += [
                (y1, text, size, bold and whole_block_bold and _HAS_WORD.search(text) is not None)
                for y1, text, size, bold in block_lines
            ]
        body = sorted(size for _, _, size, bold in lines if not bold)
        body_size = body[len(body) // 2] if body else 0.0
        found: list[tuple[float, str]] = []
        for y1, text, size, bold in lines:
            if not bold or not 0 < len(text) <= TABLE_TITLE_MAX_CHARS:
                continue
            is_sub = body_size == 0.0 or size <= body_size * SUBHEADING_MAX_RATIO
            found.append((y1, text if is_sub else ""))
        return sorted(found)

    def _extract_table_rows(
        self, table: Any, page_number: int, tab_idx: int, title: str = ""
    ) -> list[ExtractedChunk]:
        """Extract individual rows from a table as searchable elements.

        Each row is prefixed with the table's title so that a row read alone (retrieval,
        citation) keeps its meaning, e.g. "Inverter alarm codes — Code: AL-01 | ...".
        """
        rows_chunks: list[ExtractedChunk] = []
        extracted_data = table.extract()
        if not extracted_data or len(extracted_data) < 2:
            return rows_chunks

        headers = [
            str(h).strip() if h is not None else f"Col_{i}" for i, h in enumerate(extracted_data[0])
        ]
        title = title or form_sheet_subject(extracted_data)

        for row_idx, row in enumerate(extracted_data[1:], start=1):
            row_dict: dict[str, Any] = {}
            row_text_parts: list[str] = []

            for h, cell in zip(headers, row, strict=False):
                val = str(cell).strip() if cell is not None else ""
                row_dict[h] = val
                if val:
                    row_text_parts.append(f"{h}: {val}")

            row_content = " | ".join(row_text_parts)
            if not row_content.strip():
                continue
            if title:
                row_content = f"{title} — {row_content}"

            element_id = f"P{page_number:02d}-TAB{tab_idx:02d}-R{row_idx:02d}"
            content_hash = hashlib.sha256(row_content.encode("utf-8")).hexdigest()

            rows_chunks.append(
                ExtractedChunk(
                    element_id=element_id,
                    element_type=ElementType.TABLE_ROW,
                    page_number=page_number,
                    content_text=row_content,
                    structured_data={
                        "headers": headers,
                        "row_data": row_dict,
                        "table_index": tab_idx,
                        "row_index": row_idx,
                        "table_title": title,
                    },
                    content_hash_sha256=content_hash,
                )
            )

        return rows_chunks

    def _extract_figures(self, page: pymupdf.Page, page_number: int) -> list[ExtractedChunk]:
        """Extract embedded images with their figure ID and caption.

        Two labelling styles are recognised: GridSight's own `FIG-01 : caption` labels, and the
        published style `Figure 2-1: caption` (IEA-PVPS reports and similar). A page whose
        images carry a figure caption holds technical figures; uncaptioned images are kept as
        illustrations.
        """
        fig_chunks: list[ExtractedChunk] = []
        images = page.get_images()
        if not images:
            return fig_chunks

        page_text = page.get_text()

        # Prefer the label *defined* on this page ("FIG-04 : caption"), not one merely mentioned.
        defined = re.findall(r"^\s*(FIG-\d+)\s*[:\-\u2013]", page_text, re.MULTILINE)
        fig_refs = defined or re.findall(r"FIG-\d+", page_text)
        published = None if fig_refs else _FIGURE_CAPTION.search(page_text)
        is_technical = bool(fig_refs) or published is not None
        # Published figure numbers repeat across a report (a second "Figure 6" in another
        # chapter), so those figures keep a page-based ID and store their label alongside.
        default_fig_id = fig_refs[0] if fig_refs else f"FIG-P{page_number:02d}"
        figure_label = published.group(1) if published else ""

        caption = ""
        if published:
            caption = page_text[published.start() :].strip().split("\n", 1)[0].strip()
        else:
            for line in page_text.splitlines():
                line_s = line.strip()
                if default_fig_id in line_s:
                    caption = line_s
                    break

        image_kind = (
            "technical_diagram"
            if is_technical
            else ("cover_illustration" if page_number == 1 else "illustration")
        )

        for img_idx, img_info in enumerate(images, start=1):
            xref = img_info[0]
            base_image = page.parent.extract_image(xref)
            image_bytes = base_image.get("image")

            if not image_bytes:
                continue

            # Standardize image to PNG
            png_bytes = self._convert_to_png(image_bytes)
            img_hash = hashlib.sha256(png_bytes).hexdigest()

            fig_id = default_fig_id if img_idx == 1 else f"{default_fig_id}_{img_idx}"
            content_text = f"Figure {fig_id}: {caption}" if caption else f"Figure {fig_id}"

            fig_chunks.append(
                ExtractedChunk(
                    element_id=fig_id,
                    element_type=ElementType.FIGURE,
                    page_number=page_number,
                    content_text=content_text,
                    structured_data={
                        "figure_id": fig_id,
                        "figure_label": figure_label,
                        "caption": caption,
                        "image_format": "png",
                        "width": base_image.get("width"),
                        "height": base_image.get("height"),
                        "is_technical_diagram": is_technical,
                        "image_kind": image_kind,
                    },
                    content_hash_sha256=img_hash,
                    image_bytes=png_bytes,
                    caption=caption,
                )
            )

        return fig_chunks

    def _extract_paragraphs(
        self,
        page: pymupdf.Page,
        page_number: int,
        table_rects: list[pymupdf.Rect],
        headings: list[tuple[float, str]] | None = None,
    ) -> list[ExtractedChunk]:
        """Extract text paragraphs, excluding regions covered by tables and headers/footers.

        A short paragraph (a checklist item, a line of an untagged table) is prefixed with the
        sub-heading above it, as table rows are: "☐ DC supply, about 1.2 x Voc" alone does not
        say it is equipment to bring "Before you start".
        """
        para_chunks: list[ExtractedChunk] = []
        blocks = page.get_text("blocks")
        para_idx = 1

        for block in blocks:
            # block format: (x0, y0, x1, y1, text, block_no, block_type)
            if len(block) < 7 or block[6] != 0:  # 0 indicates text block
                continue

            rect = pymupdf.Rect(block[:4])
            text = block[4].strip()

            # Skip header / footer lines
            if self._is_header_or_footer(text, page_number):
                continue

            # Skip if text block overlaps significantly with any extracted table
            if any(rect.intersects(t_rect) for t_rect in table_rects):
                continue

            # Skip pure figure caption lines already captured with figures
            if re.match(r"^FIG-\d+\s*:", text):
                continue

            if len(text) < 15:  # Skip tiny fragments
                continue

            element_id = f"P{page_number:02d}-PARA-{para_idx:02d}"
            heading = self._heading_above(headings or [], rect.y0, text)
            if heading and len(text) < SHORT_PARA_CHARS:
                text = f"{heading} — {text}"
            content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

            para_chunks.append(
                ExtractedChunk(
                    element_id=element_id,
                    element_type=ElementType.TEXT_PARA,
                    page_number=page_number,
                    content_text=text,
                    structured_data={
                        "block_rect": [rect.x0, rect.y0, rect.x1, rect.y1],
                        "section_heading": heading,
                    },
                    content_hash_sha256=content_hash,
                )
            )
            para_idx += 1

        return para_chunks

    def _ocr_blocks(self, page: pymupdf.Page) -> list[tuple[str, list[float]]] | None:
        """OCR text blocks (text, rect) of a page; None when Tesseract is unavailable."""
        tessdata = find_tessdata()
        if tessdata is None:
            return None
        textpage = page.get_textpage_ocr(
            language=self.ocr_languages, dpi=self.ocr_dpi, full=True, tessdata=tessdata
        )
        blocks: list[tuple[str, list[float]]] = []
        for block in page.get_text("blocks", textpage=textpage):
            if len(block) < 7 or block[6] != 0:
                continue
            text = " ".join(str(block[4]).split())
            if len(text) >= MIN_OCR_BLOCK_CHARS:
                blocks.append((text, [float(v) for v in block[:4]]))
        return blocks

    def _handle_scanned_page(self, page: pymupdf.Page, page_number: int) -> list[ExtractedChunk]:
        """OCR a scanned / low-text page into citable text blocks (P05-OCR-01, -02, ...).

        The page image is attached to the first block so the scan can be displayed. Without
        Tesseract, or when OCR finds no text, one flagged placeholder chunk is returned.
        """
        png_bytes = page.get_pixmap(dpi=150).tobytes("png")
        raw_text = page.get_text().strip()
        base: dict[str, Any] = {"is_scanned": True, "raw_length": len(raw_text)}

        try:
            blocks = self._ocr_blocks(page)
        except Exception:  # corrupt page image, missing language pack, ...
            logger.exception("OCR failed on page %d", page_number)
            blocks = []
        if blocks:
            return [
                ExtractedChunk(
                    element_id=f"P{page_number:02d}-OCR-{idx:02d}",
                    element_type=ElementType.OCR_PAGE,
                    page_number=page_number,
                    content_text=text,
                    structured_data={
                        **base,
                        "ocr_status": "ok",
                        "ocr_engine": "tesseract",
                        "ocr_languages": self.ocr_languages,
                        "block_rect": rect,
                    },
                    content_hash_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    image_bytes=png_bytes if idx == 1 else None,
                )
                for idx, (text, rect) in enumerate(blocks, start=1)
            ]

        if blocks is None:
            logger.warning(
                "Page %d looks scanned but Tesseract is not installed: text not extracted",
                page_number,
            )
        text_content = (
            f"[SCANNED_PAGE] {raw_text}"
            if raw_text
            else f"[UNREADABLE_SCANNED_PAGE] Page {page_number}"
        )
        return [
            ExtractedChunk(
                element_id=f"P{page_number:02d}-OCR-01",
                element_type=ElementType.OCR_PAGE,
                page_number=page_number,
                content_text=text_content,
                structured_data={
                    **base,
                    "ocr_status": "unavailable" if blocks is None else "no_text",
                },
                content_hash_sha256=hashlib.sha256(png_bytes).hexdigest(),
                image_bytes=png_bytes,
            )
        ]

    def _convert_to_png(self, img_bytes: bytes) -> bytes:
        """Convert arbitrary image bytes into normalized PNG bytes."""
        try:
            with Image.open(io.BytesIO(img_bytes)) as img:
                out = io.BytesIO()
                img.save(out, format="PNG")
                return out.getvalue()
        # Pillow raises many types on odd images; the original bytes are kept as they are.
        except Exception:  # noqa: BLE001
            return img_bytes

    def _is_header_or_footer(self, text: str, page_number: int) -> bool:
        """Check if a text block is a running header or footer."""
        normalized = text.replace(" ", "").lower()
        # Running header/footer: a short block carrying this page's number (any publisher).
        marker = re.compile(rf"(?:^|[|\-])page:?{page_number}(?:(?:/|of|sur)\d+)?(?:$|[|\-])")
        if len(normalized) <= 80 and (
            marker.search(normalized) or normalized.endswith(f"page{page_number}")
        ):
            return True
        return normalized in (f"page{page_number}", str(page_number))
