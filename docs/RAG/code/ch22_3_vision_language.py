from ch22_alder import pages
from ch22_clip import Clip

clip, PAGE_IMAGES = Clip(), pages()
QUESTIONS = {
    "manual": ["how do I clear a printer jam", "where does paper get stuck",
               "open the cover of the label printer"],
    "rates": ["price to send a parcel to the islands",
              "what does a 10 kg parcel cost", "delivery rates by zone"],
    "chart": ["what caused the most delays", "delays last November",
              "how often was snow the problem"],
    "notices": ["when does depot B close on holidays",
                "do visitors need to sign in",
                "who needs a forklift licence"]}
whole = {n: clip.images([image]) for n, image in PAGE_IMAGES.items()}


def best(index: dict, question: str) -> str:
    query = clip.texts([question])[0]
    return max(index, key=lambda name: float((index[name] @ query).max()))


def score(label: str, index: dict) -> None:
    missed = [q for name, asked in QUESTIONS.items() for q in asked
              if best(index, q) != name]
    print(f"{label:8}{12 - len(missed)}/12  missed: {missed}")


if __name__ == "__main__":
    score("cropped", whole)


import numpy as np


def padded(image):
    height, width, _ = image.shape
    side = max(height, width)
    canvas = np.full((side, side, 3), 255, np.uint8)
    top, left = (side - height) // 2, (side - width) // 2
    canvas[top:top + height, left:left + width] = image
    return canvas


def tiles(image):
    height, width, _ = image.shape
    return [image] + [
        image[r * height // 2:(r + 1) * height // 2,
              c * width // 2:(c + 1) * width // 2]
        for r in range(2) for c in range(2)]


if __name__ == "__main__":
    score("padded", {n: clip.images([padded(i)])
                     for n, i in PAGE_IMAGES.items()})
    score("tiled", {n: clip.images(tiles(i)) for n, i in PAGE_IMAGES.items()})
