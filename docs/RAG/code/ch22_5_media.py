import fitz

from ch22_alder import CAUSES, chart_page, render
from ch22_clip import Clip

clip = Clip()


def chart(counts):
    doc = fitz.open()
    sheet = doc.new_page(width=400, height=280)
    chart_page(sheet, [(c, n) for (c, _), n in zip(CAUSES, counts)])
    return render(sheet)


if __name__ == "__main__":
    true, reversed_ = clip.images([chart((3, 2, 1)), chart((1, 2, 3))])
    claim = clip.texts(["sorter faults caused most delays"])[0]
    print(f"charts to each other {true @ reversed_:.3f}")
    print(f"true chart {true @ claim:.3f}  reversed {reversed_ @ claim:.3f}")


if __name__ == "__main__":
    cause, count = max(CAUSES, key=lambda c: c[1])
    print(cause, count)


import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from ch22_alder import PICTURES, picture


def frames() -> list[np.ndarray]:
    with tempfile.TemporaryDirectory() as folder:
        d = Path(folder)
        for i, draw in enumerate(PICTURES.values()):
            Image.fromarray(picture(draw)).save(d / f"s{i}.png")
        run = ["ffmpeg", "-v", "error"]
        subprocess.run(run + ["-framerate", "1/5", "-i", d / "s%d.png",
                              "-r", "10", "-pix_fmt", "yuv420p",
                              d / "clip.mp4"], check=True)
        subprocess.run(run + ["-i", d / "clip.mp4", "-vf", "fps=1",
                              d / "f%03d.png"], check=True)
        return [np.asarray(Image.open(f).convert("RGB"))
                for f in sorted(d.glob("f*.png"))]


def keyframes(vectors, threshold: float = 0.95) -> list[int]:
    kept = [0]
    for second in range(1, len(vectors)):
        if vectors[second] @ vectors[kept[-1]] < threshold:
            kept.append(second)
    return kept


if __name__ == "__main__":
    vectors = clip.images(frames())
    kept = keyframes(vectors)
    print(f"{len(vectors)} frames, kept at seconds {kept}")
    query = clip.texts(["a fire"])[0]
    print("fire from second", max(kept, key=lambda s: vectors[s] @ query))


SEGMENTS = [(0, "Morning everyone."), (4, "Sorter S2 stopped again"),
            (7, "so Nordline parcels will be late."),
            (31, "Snow is forecast for Friday.")]


def windows(segments, seconds: int = 20) -> list[tuple[int, str]]:
    out = []
    for start, text in segments:
        if out and start - out[-1][0] < seconds:
            out[-1] = (out[-1][0], f"{out[-1][1]} {text}")
        else:
            out.append((start, text))
    return out


if __name__ == "__main__":
    for start, text in windows(SEGMENTS):
        print(f"{start:3}s  {text}")


import ast

SOURCE = '''def delay_counts(orders):
    return Counter(o.cause for o in orders)


def draw_chart(page, causes):
    for cause, count in causes:
        page.draw_rect(bar(count))
'''


def functions(source: str) -> list[tuple[str, int, int]]:
    return [(node.name, node.lineno, node.end_lineno)
            for node in ast.parse(source).body
            if isinstance(node, ast.FunctionDef)]


if __name__ == "__main__":
    for name, first, last in functions(SOURCE):
        print(f"{name:13} lines {first}-{last}")
