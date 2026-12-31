PER_PAGE = {
    "one text vector, 384 floats": 384 * 4,
    "one CLIP vector, 512 floats": 512 * 4,
    "five tile vectors": 5 * 512 * 4,
    "ColPali, paper's figure": 257.5 * 1024,
}

if __name__ == "__main__":
    for name, size in PER_PAGE.items():
        print(f"{name:28}{size * 1_000_000 / 1e9:7.1f} GB per million")


import hashlib

from ch22_alder import document, render


def fingerprint(page) -> str:
    return hashlib.sha256(render(page).tobytes()).hexdigest()


def to_index(doc, seen: set[str]) -> list[int]:
    new = []
    for number, page in enumerate(doc):
        key = fingerprint(page)
        if key not in seen:
            seen.add(key)
            new.append(number)
    return new


if __name__ == "__main__":
    seen: set[str] = set()
    print("first upload:", to_index(document(), seen))
    edited = document()
    edited[1].insert_text((40, 250), "Prices from 1 January.")
    print("second upload:", to_index(edited, seen))
