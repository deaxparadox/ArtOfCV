import fitz

from ch22_alder import PAGES, document, render

source, scan = document(), fitz.open()
for page in source:
    copy = scan.new_page(width=page.rect.width, height=page.rect.height)
    copy.insert_image(copy.rect, pixmap=page.get_pixmap(dpi=144))

if __name__ == "__main__":
    print([page.get_text() for page in scan])


from rapidocr_onnxruntime import RapidOCR

engine = RapidOCR()


def read(page) -> list[tuple[float, float, str]]:
    found, _ = engine(render(page))
    return [(box[0][0], (box[0][1] + box[2][1]) / 2, text)
            for box, text, _ in found or []]


if __name__ == "__main__":
    for x, y, text in read(scan[1])[-6:]:
        print(f"x={x:4.0f} y={y:4.0f}  {text}")


def rows(boxes, tolerance: int = 20) -> list[list[str]]:
    grouped, last = [], None
    for x, y, text in sorted(boxes, key=lambda b: b[1]):
        if last is None or y - last > tolerance:
            grouped.append([])
        grouped[-1].append((x, text))
        last = y
    return [[text for _, text in sorted(row)] for row in grouped]


if __name__ == "__main__":
    for row in rows(read(scan[1])):
        print(row)


def columns(page) -> str:
    boxes, middle = read(page), render(page).shape[1] / 2
    title, body = boxes[0], boxes[1:]
    parts = [[b for b in body if (b[0] < middle) == left]
             for left in (True, False)]
    return "\n".join([title[2]] + [
        " ".join(text for _, _, text in sorted(p, key=lambda b: b[1]))
        for p in parts])


if __name__ == "__main__":
    print(columns(scan[3]))


from ch15_alder import Retrievers

CAPTION = ("Bar chart of November delays by cause: sorter fault 3, "
           "heavy snow 2, bad address 1.")


def text_of(name: str, page) -> str:
    if name == "notices":
        return columns(page)
    text = " ".join(" ".join(row) for row in rows(read(page)))
    return f"{text} {CAPTION}" if name == "chart" else text


if __name__ == "__main__":
    index = Retrievers({n: text_of(n, p) for n, p in zip(PAGES, scan)})
    for question in ("how do I clear a printer jam",
                     "what caused the most delays",
                     "when does depot B close on holidays"):
        print(f"{index.dense(question, 1)[0][0]:8} {question}")


NEEDED = {"rates": "Islands 10 kg 17.00",
          "chart": "sorter fault 3",
          "notices": "Depot B closes at 17:00"}

if __name__ == "__main__":
    for name, page in zip(PAGES, scan):
        if name in NEEDED:
            raw = " ".join(text for _, _, text in read(page))
            done = text_of(name, page).replace("\n", " ")
            want = NEEDED[name].casefold()
            print(f"{name:8}raw={want in raw.casefold()!s:6}"
                  f"processed={want in done.casefold()}")
