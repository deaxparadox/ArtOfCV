import numpy as np

from ch22_alder import PICTURES, picture
from ch22_clip import Clip

clip = Clip()
NAMES = list(PICTURES)
IMAGES = clip.images([picture(PICTURES[n]) for n in NAMES])


def search(vector: np.ndarray) -> list[tuple[str, float]]:
    scores = IMAGES @ vector
    return [(NAMES[i], float(scores[i])) for i in np.argsort(-scores)]


if __name__ == "__main__":
    print(IMAGES.shape)
    for query in ("a lorry on the road", "bad winter weather",
                  "something is burning", "a parcel ready to ship"):
        (first, high), (second, low) = search(clip.texts([query])[0])[:2]
        print(f"{first:7}{high:.3f}  then {second:7}{low:.3f}  {query}")


if __name__ == "__main__":
    for query in ("a bicycle", "a financial statement"):
        name, score = search(clip.texts([query])[0])[0]
        print(f"{name:7}{score:.3f}  {query}")


if __name__ == "__main__":
    small = picture(PICTURES["truck"])[::2, ::2]
    print(search(clip.images([small])[0])[:2])
