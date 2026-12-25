"""Write a two-page synthetic PV manual (the deployment test needs a document it may publish)."""

from __future__ import annotations

import sys

import fitz

PAGES = (
    (
        "1 Hot spot inspection",
        "Inspect the modules with an infrared camera at an irradiance above 600 W/m2. "
        "A cell that is hotter than its neighbours has a hot spot. Replace the module when the "
        "hot cell is more than 40 K above the neighbouring cells. Between 10 K and 40 K, "
        "schedule a new inspection within three months.",
    ),
    (
        "2 Cleaning",
        "Clean the modules with demineralised water early in the morning, while the glass is "
        "cold. Never use a high-pressure washer: it damages the seals of the frame.",
    ),
)


def main(path: str) -> None:
    doc = fitz.open()
    for heading, body in PAGES:
        page = doc.new_page()
        page.insert_text((72, 90), heading, fontsize=18, fontname="hebo")
        page.insert_textbox(fitz.Rect(72, 120, 520, 400), body, fontsize=11)
    doc.save(path)


if __name__ == "__main__":
    main(sys.argv[1])
