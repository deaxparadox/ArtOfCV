"""Shared Chapter 22 corpus: pages and pictures drawn with PyMuPDF."""
from pathlib import Path

import fitz
import numpy as np

RED, BLUE, GREY, BLACK = (0.85, 0.1, 0.1), (0.1, 0.3, 0.8), (0.6,) * 3, (0,) * 3
CAUSES = [("Sorter fault", 3), ("Heavy snow", 2), ("Bad address", 1)]


def manual_page(page) -> None:
    page.insert_text((40, 50), "Label printer: clearing a jam", fontsize=18)
    page.draw_rect((60, 90, 260, 190), color=BLACK, width=2)
    page.draw_rect((90, 70, 230, 90), color=BLACK, fill=GREY)
    page.draw_circle((200, 150), 14, color=RED, fill=RED)
    page.draw_line((320, 150), (222, 150), color=RED, width=3)
    page.insert_text((300, 135), "jam here", fontsize=12, color=RED)
    page.insert_text((40, 230), "Open the cover and pull the label out.")


def rate_page(page) -> None:
    page.insert_text((40, 50), "Parcel rates", fontsize=18)
    rows = [("Zone", "Weight", "Price"), ("North", "10 kg", "9.00"),
            ("South", "10 kg", "8.00"), ("Islands", "10 kg", "17.00")]
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            box = (40 + 100 * c, 70 + 30 * r, 140 + 100 * c, 100 + 30 * r)
            page.draw_rect(box, color=BLACK)
            page.insert_text((box[0] + 8, box[1] + 20), cell)


def chart_page(page, causes=CAUSES) -> None:
    page.insert_text((40, 50), "Delays in November", fontsize=18)
    for i, (cause, count) in enumerate(causes):
        left = 60 + 110 * i
        page.draw_rect((left, 220 - 45 * count, left + 60, 220),
                       color=BLUE, fill=BLUE)
        page.insert_text((left, 240), cause)


def notice_page(page) -> None:
    page.insert_text((40, 40), "Depot notices", fontsize=18)
    left = ["Depot A closes at", "13:00 on holidays.", "Visitors sign in",
            "at reception."]
    right = ["Depot B closes at", "17:00 on holidays.", "Forklift drivers",
             "need a licence."]
    for i in range(4):
        page.insert_text((40, 80 + 20 * i), left[i])
        page.insert_text((230, 80 + 20 * i), right[i])


PAGES = {"manual": manual_page, "rates": rate_page,
         "chart": chart_page, "notices": notice_page}


def document(names=tuple(PAGES)) -> fitz.Document:
    doc = fitz.open()
    for name in names:
        PAGES[name](doc.new_page(width=400, height=280))
    return doc


def render(page, dpi: int = 144) -> np.ndarray:
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    return np.frombuffer(pix.samples, np.uint8).reshape(
        pix.height, pix.width, 3).copy()


def pages(dpi: int = 144) -> dict[str, np.ndarray]:
    doc = document()
    return {name: render(doc[i], dpi) for i, name in enumerate(PAGES)}


def truck(page) -> None:
    page.draw_rect((40, 70, 170, 160), color=BLACK, fill=BLUE)
    page.draw_rect((170, 100, 225, 160), color=BLACK, fill=BLUE)
    page.draw_rect((180, 108, 212, 130), color=BLACK, fill=(0.8, 0.9, 1))
    for x in (75, 190):
        page.draw_circle((x, 165), 18, color=BLACK, fill=BLACK)
    page.draw_line((0, 185), (256, 185), color=GREY, width=3)


def parcel(page) -> None:
    brown, tape = (0.72, 0.53, 0.3), (0.9, 0.8, 0.55)
    front = [(60, 90), (170, 90), (170, 200), (60, 200), (60, 90)]
    top = [(60, 90), (100, 55), (210, 55), (170, 90), (60, 90)]
    side = [(170, 90), (210, 55), (210, 165), (170, 200), (170, 90)]
    for face in (front, top, side):
        page.draw_polyline(face, color=BLACK, fill=brown)
    page.draw_rect((105, 90, 125, 200), color=None, fill=tape)


def snow(page) -> None:
    page.draw_rect((0, 0, 256, 256), color=None, fill=(0.55, 0.65, 0.8))
    page.draw_rect((0, 200, 256, 256), color=None, fill=(1, 1, 1))
    rng = np.random.default_rng(0)
    for x, y in rng.integers(5, 250, size=(120, 2)):
        page.draw_circle((int(x), int(y)), 3, color=None, fill=(1, 1, 1))


def fire(page) -> None:
    page.draw_rect((0, 0, 256, 256), color=None, fill=(0.1, 0.1, 0.12))
    for colour, width, top in (((0.9, 0.2, 0), 90, 50),
                               ((1, 0.55, 0), 60, 100),
                               ((1, 0.9, 0.2), 30, 150)):
        flame = [(128 - width, 220), (128, top), (128 + width, 220)]
        page.draw_polyline([*flame, flame[0]], color=None, fill=colour)


PICTURES = {"truck": truck, "parcel": parcel, "snow": snow, "fire": fire}


def picture(draw, label: str = "") -> np.ndarray:
    doc = fitz.open()
    page = doc.new_page(width=256, height=256)
    draw(page)
    if label:
        page.draw_rect((20, 100, 236, 160), color=BLACK, fill=(1, 1, 1))
        page.insert_text((40, 142), label, fontsize=34)
    return render(page, 72)
