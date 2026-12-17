# 6.3 Parse PDFs without losing headings, cells, and reading order

Alder has downloaded the approved handbook. In the PDF viewer, the reader sees a weekday column next to a holiday column. The extractor puts both headings at the top and both times beneath them. Every visible word survived. The result still lost the relationship that tells the assistant whether 15:30 or 13:00 applies.

## Choose extraction according to what the page contains

**Parsing** turns a source file into text and structure the ingestion pipeline can use. A **text layer** contains text encoded in the PDF, often with locations on the page. Extracting native text uses that representation directly. A scanned page can instead contain only an image of text. **Optical character recognition** or **OCR** turns pixels into recognized characters. OCR can recover otherwise unavailable text and can make mistakes in punctuation, digits, or identifiers. Check critical values, particularly times and part codes. Some pages have both native text and embedded images. Inspect the regions that matter before deciding whether OCR is needed. A tiny native page number does not prove the table in the center is searchable.

**Layout-aware parsing** uses page geometry and structure to decide what text belongs together and in what order. A **bounding box** is a rectangle marking a region on the page. A two-column page may need the full left column read before the right. Global sorting by vertical position can interleave them. Headers and footers can repeat on every page and crowd search results. Preserve genuine section headings and page numbers as metadata where useful, and remove repeated furniture only once you understand the template.

```text
+----------------------+----------------------+
| Weekday policy       | Holiday policy       |
| Orders close 15:30   | Orders close 13:00   |
+----------------------+----------------------+
read down the left column, then down the right
```

A table presents a similar problem. Keep each value associated with its column and row headers. When Alder stores the cutoff row, “Depot A | Weekday | 15:30” preserves more useful evidence than the isolated time. Tables can have merged cells, repeated headers on continuation pages, missing borders, or footnotes that change the meaning of a row. A parser may need to represent those relationships separately. For a figure or diagram, store its caption, page and region, and a reference to the original image if it provides evidence. Recognizing a caption or text inside a figure does not establish that the labels and arrows were interpreted correctly.

## Test the two page types and one table

Use Python 3.13 and PyMuPDF 1.26.7. The script constructs three pages in memory so the input remains reproducible. The first has native text and known columns. The second contains a ruled table. The third reuses the first page’s image but contains no text layer. Install the library inside `docs/RAG/code/.venv`.

```bash
mkdir -p .venv/work
TMPDIR="$PWD/.venv/work" .venv/bin/python -B -m pip install --no-cache-dir PyMuPDF==1.26.7
```

First inspect the native page with `get_text()`. The output follows the content order in this fixture and mixes headings. Then use `get_text(clip=...)` with one rectangle per column, omitting the page header and footer. For the table, `read_grid` walks known adjacent horizontal and vertical boundaries, extracts each cell, and preserves row order. Real layouts can require a detector such as PyMuPDF's `find_tables()` or a format-specific parser. Coordinates are fixed here to make the association between bounds and text visible.

Finally, `get_pixmap()` renders the first page to pixels. `insert_image` puts those pixels on the third page. When native extraction returns an empty string and the page has an image, the fixture routes it to OCR. It exercises the routing decision and does not run an OCR engine. In a full pipeline, run OCR on the appropriate page or region and keep its provenance. A blank page may be harmless. A required table with no readable body needs attention before publishing.

Run [`ch6_3_document_parsing.py`](code/ch6_3_document_parsing.py) from `docs/RAG/code` with `.venv/bin/python -B ch6_3_document_parsing.py`.

```python
import pymupdf


GRID_X = (30, 125, 225, 325)
GRID_Y = (42, 70, 98, 126)
CUTOFF_ROWS = (
    ("Depot", "Day type", "Cutoff"),
    ("Depot A", "Weekday", "15:30"),
    ("Depot A", "Holiday", "13:00"),
)


def add_handbook_pages(document: pymupdf.Document) -> None:
    native = document.new_page(width=400, height=240)
    for x, y, text in [
        (24, 20, "Alder Operations"),
        (24, 60, "Weekday policy"),
        (220, 60, "Holiday policy"),
        (24, 86, "Orders close at 15:30."),
        (220, 86, "Orders close at 13:00."),
        (24, 224, "Internal handbook"),
    ]:
        native.insert_text((x, y), text)

    grid = document.new_page(width=400, height=240)
    for x in GRID_X:
        grid.draw_line((x, GRID_Y[0]), (x, GRID_Y[-1]))
    for y in GRID_Y:
        grid.draw_line((GRID_X[0], y), (GRID_X[-1], y))
    for y, row in zip(GRID_Y[:-1], CUTOFF_ROWS, strict=True):
        for x, value in zip(GRID_X[:-1], row, strict=True):
            grid.insert_text((x + 5, y + 18), value)

    image = document[0].get_pixmap()
    scan = document.new_page(width=400, height=240)
    scan.insert_image(scan.rect, pixmap=image)


def read_grid(page: pymupdf.Page) -> list[tuple[str, ...]]:
    rows = []
    for top, bottom in zip(GRID_Y[:-1], GRID_Y[1:], strict=True):
        row = []
        for left, right in zip(GRID_X[:-1], GRID_X[1:], strict=True):
            cell = pymupdf.Rect(left, top, right, bottom)
            row.append(page.get_text(clip=cell).strip())
        rows.append(tuple(row))
    return rows


def parsing_route(page: pymupdf.Page) -> str:
    if page.get_text().strip():
        return "native_text"
    return "needs_ocr" if page.get_image_info() else "inspect_empty_page"


def main() -> None:
    with pymupdf.open() as handbook:
        add_handbook_pages(handbook)
        native, table, scan = handbook[0], handbook[1], handbook[2]
        flat = native.get_text().splitlines()
        left = native.get_text(clip=pymupdf.Rect(20, 40, 200, 125)).splitlines()
        right = native.get_text(clip=pymupdf.Rect(210, 40, 390, 125)).splitlines()
        rows = read_grid(table)

        assert flat[1:3] == ["Weekday policy", "Holiday policy"]
        assert left == ["Weekday policy", "Orders close at 15:30."]
        assert right == ["Holiday policy", "Orders close at 13:00."]
        assert rows == list(CUTOFF_ROWS)
        assert parsing_route(native) == "native_text"
        assert parsing_route(scan) == "needs_ocr"
        print("Raw body:", flat[1:-1])
        print("Columns:", left, right)
        print("Table:", rows)
        print("Routes:", parsing_route(native), parsing_route(scan))


if __name__ == "__main__":
    main()
```

```text
Raw body: ['Weekday policy', 'Holiday policy', 'Orders close at 15:30.', 'Orders close at 13:00.']
Columns: ['Weekday policy', 'Orders close at 15:30.'] ['Holiday policy', 'Orders close at 13:00.']
Table: [('Depot', 'Day type', 'Cutoff'), ('Depot A', 'Weekday', '15:30'), ('Depot A', 'Holiday', '13:00')]
Routes: native_text needs_ocr
```

Search inherits whatever structure survives parsing. Keep a representative fixture set with native pages, scans, mixed pages, and troublesome tables. Compare the extracted rows and reading order with the source, then check that a query about weekdays retrieves a passage that still ties the correct time to that condition.

## Try it yourself

A scanned page has a native footer containing a page number. A connector only invokes OCR when the entire page has no extracted text. Will it recover the cutoff table?

**Solution.** The footer makes native extraction nonempty and the OCR branch will be skipped. Consider whether meaningful content exists in the expected body region and whether the page contains a large image there. An OCR fallback can target that region while leaving reliable native text elsewhere intact.

The parser has now identified the evidence and its structure. [Section 6.4](QA-6.4-cleaning-and-deduplication.md) removes repeated material without merging away a real policy change.

## Sources

- [PyMuPDF: Text recipes](https://pymupdf.readthedocs.io/en/latest/recipes-text.html). Discusses native extraction order, bounding areas, and table extraction.
- [PyMuPDF 1.26.7](https://pypi.org/project/pymupdf/1.26.7/). Identifies the package version used in the local example.
- [Tesseract User Manual](https://tesseract-ocr.github.io/tessdoc/), version 5.x. Documents OCR on image inputs and supported language data.

Verified on: 2026-12-17
