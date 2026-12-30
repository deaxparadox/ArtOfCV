import numpy as np

from ch17_alder import CHUNKS, QUESTIONS, ColBERT, maxsim

model = ColBERT()
INDEX = {n: model.passage(t)[1] for n, t in CHUNKS.items()}
TABLE = np.vstack(list(INDEX.values()))
OWNER = np.repeat(list(INDEX), [len(v) for v in INDEX.values()])


def candidates(query: np.ndarray, k: int) -> set[str]:
    similarity = query @ TABLE.T
    nearest = np.argsort(-similarity, axis=1)[:, :k]
    return {str(name) for name in OWNER[nearest].ravel()}

if __name__ == "__main__":
    print(len(TABLE), "token vectors for", len(INDEX), "passages")
    queries = [(model.query(q)[1], gold) for q, gold, _, _ in QUESTIONS]
    for k in (1, 3, 5):
        found = first = scored = 0
        for query, gold in queries:
            names = candidates(query, k)
            found += gold in names
            scored += len(names)
            first += max(sorted(names),
                         key=lambda n: maxsim(query, INDEX[n])) == gold
        print(f"k {k}: needed passage among candidates {found}/18, "
              f"first {first}/18, scored {scored / 18:.1f} of 18")
