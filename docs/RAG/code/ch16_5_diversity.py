import numpy as np

from ch16_alder import CHUNKS, CrossEncoder, FirstStage

PASSAGES = {
    "a": "Depot A weekday orders close at 15:30.",
    "a2": "Orders for Depot A close at 15:30 on weekdays.",
    "a3": "On weekdays, Depot A stops taking orders at 15:30.",
    "holiday": "On published holidays Depot A orders close at 13:00.",
    "carrier": "The carrier collects loaded vans at 17:00.",
}
score_pairs = CrossEncoder()
encoder = FirstStage().full.encoder
names = list(PASSAGES)

if __name__ == "__main__":
    question = "when do Depot A orders close"
    scores = score_pairs(question, list(PASSAGES.values()))
    relevance = dict(zip(names, scores))
    for name in sorted(names, key=lambda n: -relevance[n]):
        print(f"{relevance[name]:6.1f}  {name}")

vectors = np.asarray(encoder.encode(list(PASSAGES.values())))
vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
similarity = {
    (x, y): float(vectors[i] @ vectors[j])
    for i, x in enumerate(names) for j, y in enumerate(names)
}

if __name__ == "__main__":
    for pair in (("a", "a2"), ("a", "a3"), ("a", "holiday"),
                 ("a", "carrier")):
        print(pair, round(similarity[pair], 2))
    depots = np.asarray(encoder.encode(
        [CHUNKS["A-weekday"], CHUNKS["B-weekday"]]))
    depots = depots / np.linalg.norm(depots, axis=1, keepdims=True)
    print("Depot A vs Depot B rules:", round(float(depots[0] @ depots[1]), 2))

def mmr(relevance: dict, k: int, lam: float) -> list[str]:
    if not relevance:
        return []
    low, span = min(relevance.values()), np.ptp(list(relevance.values()))
    scaled = {n: (s - low) / span if span else 1.0
              for n, s in relevance.items()}
    chosen: list[str] = []
    while len(chosen) < min(k, len(scaled)):
        def value(n: str) -> float:
            overlap = max((similarity[n, c] for c in chosen), default=0.0)
            return lam * scaled[n] - (1 - lam) * overlap
        rest = [n for n in scaled if n not in chosen]
        chosen.append(max(rest, key=value))
    return chosen


if __name__ == "__main__":
    for lam in (1.0, 0.7, 0.5, 0.3):
        print(lam, mmr(relevance, 3, lam))
