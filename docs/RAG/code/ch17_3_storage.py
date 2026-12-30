import numpy as np

from ch17_alder import CHUNKS, QUESTIONS, ColBERT, maxsim

GB = 1_000_000_000


def size(vectors_per_chunk: int, numbers: int, bits: int,
         chunks: int = 10_000_000) -> float:
    return chunks * vectors_per_chunk * numbers * bits / 8 / GB


if __name__ == "__main__":
    print(f"one 384-number vector   {size(1, 384, 32):8.1f} GB")
    for bits in (32, 8, 1):
        print(f"300 tokens x 96, {bits:2} bit {size(300, 96, bits):8.1f} GB")

model = ColBERT()
TOKENS = {n: model.passage(t)[0] for n, t in CHUNKS.items()}
INDEX = {n: model.passage(t)[1] for n, t in CHUNKS.items()}
QUERIES = [(model.query(q)[1], gold) for q, gold, _, _ in QUESTIONS]


def first_places(index: dict) -> int:
    return sum(max(index, key=lambda n: maxsim(q, index[n])) == gold
               for q, gold in QUERIES)


LARGEST = max(float(np.abs(v).max()) for v in INDEX.values())


def int8(v: np.ndarray, limit: float) -> np.ndarray:
    stored = np.round(v / limit * 127).astype(np.int8)
    return stored.astype(np.float32) * limit / 127


def one_bit(v: np.ndarray) -> np.ndarray:
    return np.where(v > 0, 1.0, -1.0) / np.sqrt(v.shape[1])


if __name__ == "__main__":
    print(f"largest value stored: {LARGEST:.2f}")
    for label, shrink in (("32 bit", lambda v: v),
                          ("8 bit, range 1", lambda v: int8(v, 1.0)),
                          ("8 bit, fitted", lambda v: int8(v, LARGEST)),
                          ("1 bit", one_bit)):
        right = first_places({n: shrink(v) for n, v in INDEX.items()})
        print(f"{label:16}first {right}/18")

def pool(v: np.ndarray, protect: int) -> np.ndarray:
    kept, rest = list(v[:protect]), list(v[protect:])
    target = max(1, len(rest) // 2)
    while len(rest) > target:
        stack = np.stack(rest)
        similarity = stack @ stack.T
        np.fill_diagonal(similarity, -np.inf)
        i, j = divmod(int(similarity.argmax()), len(rest))
        merged = rest[i] + rest[j]
        rest = [x for k, x in enumerate(rest) if k not in (i, j)]
        rest.append(merged / np.linalg.norm(merged))
    return np.stack(kept + rest)


if __name__ == "__main__":
    print(TOKENS["E-4022"][:4])
    for protect in (0, 1, 2):
        small = {n: pool(v, protect) for n, v in INDEX.items()}
        count = sum(len(v) for v in small.values())
        print(f"protect {protect}: {count} of "
              f"{sum(len(v) for v in INDEX.values())} vectors, "
              f"first {first_places(small)}/18")
