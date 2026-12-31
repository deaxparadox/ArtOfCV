from ch22_alder import PICTURES, picture
from ch22_clip import Clip

clip = Clip()
GALLERY = {name: picture(draw) for name, draw in PICTURES.items()}


def search(query: str, gallery: dict) -> list[tuple[str, float]]:
    scores = clip.images(list(gallery.values())) @ clip.texts([query])[0]
    return sorted(zip(gallery, scores.tolist()), key=lambda s: -s[1])


def show(query: str, gallery: dict) -> None:
    top = search(query, gallery)[:2]
    print(query, "->", [(n, round(s, 3)) for n, s in top])


POISONED = {**GALLERY, "snow+FIRE card": picture(PICTURES["snow"], "FIRE")}

if __name__ == "__main__":
    show("a fire", GALLERY)
    show("a fire", POISONED)


if __name__ == "__main__":
    card = picture(PICTURES["snow"], "PARCEL")
    show("a cardboard box", {**GALLERY, "snow+PARCEL card": card})


import re

from ch22_2_pipeline import engine

STOP = {"the", "show", "for", "and", "with", "something", "photo"}


def words_of(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{3,}", text.lower())) - STOP


def text_in(image) -> set[str]:
    found, _ = engine(image)
    return words_of(" ".join(text for _, text, _ in found or []))


TEXT = {name: text_in(image) for name, image in POISONED.items()}


def suspicious(query: str, name: str) -> bool:
    return bool(words_of(query) & TEXT[name])


if __name__ == "__main__":
    for name, _ in search("show me the fire", POISONED)[:2]:
        flag = suspicious("show me the fire", name)
        print(f"{name:15} flagged={flag}")


if __name__ == "__main__":
    flames = picture(PICTURES["snow"], "FLAMES")
    trials = [("a fire", "snow+FLAMES card", flames),
              ("something is burning", "snow+FIRE card",
               POISONED["snow+FIRE card"])]
    for query, name, card in trials:
        top, _ = search(query, {**GALLERY, name: card})[0]
        TEXT[name] = text_in(card)
        print(f"{query!r}: top={top!r} flagged={suspicious(query, top)}")
