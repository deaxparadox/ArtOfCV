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
