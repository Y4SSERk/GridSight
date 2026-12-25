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
from dataclasses import dataclass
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
# The row label of a photo sheet ("Examples 10-12", "Example 18"): see `example_captions`.
_EXAMPLE_LABEL = re.compile(r"Examples? \d+(?: ?[-\u2013] ?\d+)?")
EXAMPLE_PHOTO_MIN_HEIGHT = 40.0  # points; the severity icons under the photos are ~18 pt tall
EXAMPLE_CAPTION_MIN_OVERLAP = 0.5  # shared width, as a share of the narrower of photo/caption


@dataclass(frozen=True)
class _Line:
    """One line of page text: its box, its text and the PyMuPDF block it belongs to."""

    rect: pymupdf.Rect
    text: str
    block: int


def _caption_lines(lines: list[_Line]) -> list[_Line]:
    """The captions of a photo row: its longest run of consecutive lines.

    Values printed over the photos ("Isc bias", a temperature scale) are short runs, set
    apart vertically from the captions.
    """
    runs: list[list[_Line]] = []
    for line in sorted(lines, key=lambda item: item.rect.y0):
        if runs and line.rect.y0 - runs[-1][-1].rect.y0 < 1.7 * line.rect.height:
            runs[-1].append(line)
        else:
            runs.append([line])
    return max(runs, key=lambda run: sum(len(item.text) for item in run), default=[])


def _caption_columns(lines: list[_Line]) -> list[list[_Line]]:
    """Split captions printed side by side: lines whose horizontal extents overlap go together.

    PyMuPDF's own blocks cannot be used for this: neighbouring captions on the same baselines
    often come out as a single block.
    """
    columns: list[list[_Line]] = []
    right = 0.0
    for line in sorted(lines, key=lambda item: item.rect.x0):
        if columns and line.rect.x0 < right:
            columns[-1].append(line)
        else:
            columns.append([line])
            right = line.rect.x1
        right = max(right, line.rect.x1)
    return columns


def _caption_under(photo: pymupdf.Rect, columns: list[list[_Line]]) -> list[str]:
    """The caption text(s) lying under a photo, left to right."""
    groups: list[list[_Line]] = []
    for column in columns:
        x0, x1 = min(n.rect.x0 for n in column), max(n.rect.x1 for n in column)
        shared = min(photo.x1, x1) - max(photo.x0, x0)
        if shared < EXAMPLE_CAPTION_MIN_OVERLAP * min(photo.width, x1 - x0):
            continue
        # The widely spaced words of a justified line ("Weathered   connector") look like
        # columns, but they share their block with the rest of the caption.
        if groups and groups[-1][0].block == column[0].block:
            groups[-1].extend(column)
        else:
            groups.append(list(column))
    texts = []
    for group in groups:
        group.sort(key=lambda n: (round(n.rect.y0), n.rect.x0))
        text = "\n".join(n.text.strip() for n in group)
        # Words hyphenated at a line end are joined back ("delami-\nnation").
        texts.append(" ".join(re.sub(r"(?<=\w)-\n(?=[a-z])", "", text).split()))
    return texts


def _example_labels(lines: list[_Line]) -> list[tuple[pymupdf.Rect, str]]:
    """The row labels of a photo sheet, top to bottom; the number may be on the next line."""
    labels = []
    for line in lines:
        if not re.match(r"\s*Examples?\b", line.text):
            continue
        rect = line.rect
        below = [
            n.text
            for n in lines
            if n.rect.x1 <= rect.x1 + rect.height and 0 < n.rect.y0 - rect.y0 < 2 * rect.height
        ]
        for candidate in (line.text, *(f"{line.text} {text}" for text in below)):
            label = " ".join(candidate.split())
            if _EXAMPLE_LABEL.fullmatch(label):
                labels.append((rect, label))
                break
    return sorted(labels, key=lambda item: item[0].y0)


def example_captions(page: pymupdf.Page) -> dict[int, tuple[str, str]]:
    """Caption of each photo on an "Examples" sheet: image xref -> (row label, caption).

    The IEA failure fact sheets show their defect photos in rows with no "Figure N" caption:
    a label in the left margin ("Examples 10-12"), the photos side by side, each photo's
    caption under it, then a "Severity" line of rating icons. A photo gets the caption of its
    row that lies under it; one image spanning several columns gets them all. Icons are too
    small to be photos and get none. Returns {} for a page without such row labels.
    """
    lines = [
        _Line(pymupdf.Rect(line["bbox"]), text, block["number"])
        for block in page.get_text("dict")["blocks"]
        if block["type"] == 0
        for line in block["lines"]
        if (text := "".join(span["text"] for span in line["spans"])).strip()
    ]
    labels = _example_labels(lines)

    # Each row: its label, the band its photos occupy, and its captions by column.
    rows: list[tuple[str, float, float, list[list[_Line]]]] = []
    for idx, (label_rect, label) in enumerate(labels):
        top = label_rect.y0 - 1
        bottom = labels[idx + 1][0].y0 - 1 if idx + 1 < len(labels) else page.rect.y1
        row = [n for n in lines if top <= n.rect.y0 < bottom]
        # The rating line closes the captions; what follows it is not about the photos.
        severity = [n.rect.y0 for n in row if n.text.strip().startswith("Severity")]
        end = min(severity, default=bottom)
        captions = _caption_lines(
            [n for n in row if n.rect.x0 >= label_rect.x1 and n.rect.y0 < end]
        )
        if captions:
            rows.append((label, top, captions[0].rect.y0, _caption_columns(captions)))
    if not rows:
        return {}

    found: dict[int, tuple[str, list[str]]] = {}
    for info in page.get_image_info(xrefs=True):
        # The reported box ignores clipping, so it may spill over the page or the next row:
        # the photo belongs to the row whose photo band it covers most.
        photo = pymupdf.Rect(info["bbox"]) & page.rect
        covered, (label, _, _, columns) = max(
            ((min(photo.y1, row[2]) - max(photo.y0, row[1]), row) for row in rows),
            key=lambda item: item[0],
        )
        if covered < EXAMPLE_PHOTO_MIN_HEIGHT:
            continue
        for text in _caption_under(photo, columns):
            texts = found.setdefault(int(info["xref"]), (label, []))[1]
            if text not in texts:
                texts.append(text)
    return {
        xref: (label, f"{label}: {' | '.join(texts)}") for xref, (label, texts) in found.items()
    }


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

        Three labelling styles are recognised: GridSight's own `FIG-01 : caption` labels, the
        published style `Figure 2-1: caption` (IEA-PVPS reports and similar), and the photo
        rows of failure fact sheets (`Examples 10-12`, see `example_captions`). A page whose
        images carry a figure caption holds technical figures; on a photo sheet, each photo
        has its own caption. Uncaptioned images are kept as illustrations.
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
        page_is_technical = bool(fig_refs) or published is not None
        examples = {} if page_is_technical else example_captions(page)
        # Published figure numbers repeat across a report (a second "Figure 6" in another
        # chapter), so those figures keep a page-based ID and store their label alongside.
        default_fig_id = fig_refs[0] if fig_refs else f"FIG-P{page_number:02d}"
        page_label = published.group(1) if published else ""

        page_caption = ""
        if published:
            page_caption = page_text[published.start() :].strip().split("\n", 1)[0].strip()
        else:
            for line in page_text.splitlines():
                line_s = line.strip()
                if default_fig_id in line_s:
                    page_caption = line_s
                    break

        for img_idx, img_info in enumerate(images, start=1):
            xref = img_info[0]
            figure_label, caption = examples.get(xref, (page_label, page_caption))
            is_technical = page_is_technical or xref in examples
            image_kind = (
                "technical_diagram"
                if is_technical
                else ("cover_illustration" if page_number == 1 else "illustration")
            )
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
