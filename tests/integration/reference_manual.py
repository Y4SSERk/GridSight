"""A small, deterministic PV O&M manual generated for the integration suite.

The real knowledge-base PDFs are not versioned (copyright, size), so the suite builds its own
reference document: English text, an alarm table, captioned technical figures and a cover
illustration, with content the tests can assert on. Generating it keeps the suite runnable
anywhere, CI included, and its expectations exact.

Layout (page: content):
  1: cover title and cover illustration (FIG-P01, not a technical figure)
  2: FIG-01 single-line diagram; inverter controller replacement procedure PROC-PV-01
  3: FIG-02 string DC wiring diagram; string fuse B03 incident
  4: FIG-03 electroluminescence image; cell crack inspection
  5: "Inverter alarm codes" table (P05-TAB01-R01.. AL-01, AL-02, AL-03); FIG-04 thermal image
  6: FIG-05 potential induced degradation; hotspot and PID guidance
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import pymupdf
from PIL import Image, ImageDraw

if TYPE_CHECKING:
    from pathlib import Path

DOC_ID = "PV-DOC-001"
REVISION = "1.1"
EQUIPMENT_ID = "PV-SITE-01"
TITLE = "PV-SITE 01 Operation and Maintenance Manual"
FIGURE_IDS = ("FIG-01", "FIG-02", "FIG-03", "FIG-04", "FIG-05")
ALARM_ROWS = (
    ("AL-01", "Insulation fault on the DC side", "Isolate the string and measure insulation"),
    ("AL-02", "Grid overvoltage", "Check the grid connection and the protection settings"),
    ("AL-03", "Cooling fan failure", "Replace the fan of the inverter controller"),
)

_MARGIN = 50
_WIDTH = 495  # A4 width (595) minus both margins


def _image(seed: int) -> bytes:
    """A distinct PNG per figure (its hash keys the visual embedding of the test double)."""
    img = Image.new("RGB", (160, 120), (20 + seed * 37 % 200, 60 + seed * 53 % 180, 140))
    draw = ImageDraw.Draw(img)
    for i in range(seed + 2):
        draw.rectangle((10 + i * 14, 10 + i * 9, 40 + i * 14, 50 + i * 9), outline=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _text(
    page: pymupdf.Page, y: float, text: str, *, size: float = 10, bold: bool = False
) -> float:
    """Write a paragraph at height y and return the height below it."""
    rect = pymupdf.Rect(_MARGIN, y, _MARGIN + _WIDTH, y + 200)
    font = "hebo" if bold else "helv"
    spare = page.insert_textbox(rect, text, fontsize=size, fontname=font)
    return y + (200 - spare) + 12


def _figure(page: pymupdf.Page, y: float, seed: int, caption: str) -> float:
    page.insert_image(pymupdf.Rect(_MARGIN, y, _MARGIN + 200, y + 150), stream=_image(seed))
    return _text(page, y + 160, caption)


def _table(page: pymupdf.Page, y: float) -> float:
    """A ruled table (PyMuPDF detects tables from their lines)."""
    rows = [("Code", "Meaning", "Action"), *ALARM_ROWS]
    cols = (_MARGIN, _MARGIN + 70, _MARGIN + 250, _MARGIN + _WIDTH)
    height = 22
    for r, row in enumerate(rows):
        top = y + r * height
        for c, cell in enumerate(row):
            page.insert_text((cols[c] + 4, top + 15), cell, fontsize=9)
    for r in range(len(rows) + 1):
        page.draw_line((cols[0], y + r * height), (cols[-1], y + r * height))
    for x in cols:
        page.draw_line((x, y), (x, y + len(rows) * height))
    return y + len(rows) * height + 16


def build_reference_manual(path: Path) -> Path:
    """Write the reference manual to `path` (byte-identical on every call) and return it."""
    doc = pymupdf.open()

    page = doc.new_page()
    y = _text(page, 80, TITLE, size=20, bold=True)
    y = _text(page, y, "Photovoltaic plant PV-SITE 01. Revision 1.1. Field maintenance guide.")
    page.insert_image(pymupdf.Rect(_MARGIN, y, _MARGIN + 300, y + 220), stream=_image(0))

    page = doc.new_page()
    y = _text(page, 60, "1 Plant architecture", size=16, bold=True)
    y = _figure(page, y, 1, "FIG-01 : Single-line diagram of the PV-SITE 01 plant")
    y = _text(
        page,
        y,
        "The inverter controller converts the DC power of the strings into AC power. "
        "Follow procedure PROC-PV-01 for the hot replacement of the inverter controller: "
        "lock out the DC isolator, verify the absence of voltage, then swap the controller.",
    )

    page = doc.new_page()
    y = _text(page, 60, "2 String DC cabling", size=16, bold=True)
    y = _figure(page, y, 2, "FIG-02 : String DC wiring diagram and combiner box layout")
    _text(
        page,
        y,
        "Each string is connected to the combiner box through a fuse. In incident INC-117 the "
        "string fuse B03 blew after an insulation fault; replace a blown fuse only after "
        "the insulation of the string has been measured.",
    )

    page = doc.new_page()
    y = _text(page, 60, "3 Electroluminescence inspection", size=16, bold=True)
    y = _figure(page, y, 3, "FIG-03 : Electroluminescence image of a module with cracked cells")
    _text(
        page,
        y,
        "Electroluminescence imaging reveals cell cracks, broken fingers and inactive cell "
        "areas that a visual inspection misses. Cracked cells appear as dark lines.",
    )

    page = doc.new_page()
    y = _text(page, 60, "4 Alarms", size=16, bold=True)
    y = _text(page, y, "Inverter alarm codes", size=11, bold=True)
    y = _table(page, y)
    y = _figure(page, y, 4, "FIG-04 : Thermal image of a hotspot on a module")
    _text(
        page,
        y,
        "On alarm AL-01, the inverter disconnects the faulty string. A hotspot seen in a "
        "thermal image often comes with an insulation fault.",
    )

    page = doc.new_page()
    y = _text(page, 60, "5 Degradation modes", size=16, bold=True)
    y = _figure(page, y, 5, "FIG-05 : Potential induced degradation pattern across a string")
    _text(
        page,
        y,
        "Potential induced degradation (PID) lowers the power of the modules closest to the "
        "negative pole. Inspect the string with electroluminescence imaging to confirm it.",
    )

    # Fixed metadata and no creation date: identical bytes, hence an unchanged re-ingestion.
    doc.set_metadata({"title": TITLE, "producer": "GridSight test suite"})
    doc.save(str(path), garbage=4, deflate=True, no_new_id=True)
    doc.close()
    return path
