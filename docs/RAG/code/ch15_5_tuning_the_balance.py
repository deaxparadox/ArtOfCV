from ch15_4_rank_and_score_fusion import place, weighted
from ch15_alder import CHUNKS, QUESTIONS, Retrievers, content


def measure(search, split: str) -> tuple[int, float, int]:
    rows = [row for row in QUESTIONS if row[3] == split]
    places = [place(search(q), gold) for q, gold, _, _ in rows]
    first = sum(p == 1 for p in places)
    mrr = sum(1 / p for p in places if p) / len(places)
    return first, mrr, len(rows)

if __name__ == "__main__":
    noisy = Retrievers()
    clean = Retrievers({n: content(t) for n, t in CHUNKS.items()})
    dense = noisy.dense

    def fused(sparse, alpha):
        return lambda q: weighted(sparse(q), dense(q), alpha)

    def keywords(q):
        return clean.sparse(content(q))

if __name__ == "__main__":
    for alpha in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        first, mrr, n = measure(fused(noisy.sparse, alpha), "dev")
        print(f"alpha {alpha:.1f}: first {first}/{n}, MRR {mrr:.3f}")

if __name__ == "__main__":
    for alpha in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        first, mrr, n = measure(fused(keywords, alpha), "dev")
        print(f"alpha {alpha:.1f}: first {first}/{n}, MRR {mrr:.3f}")

if __name__ == "__main__":
    for label, search in (("dense only", dense),
                          ("noisy, alpha 0.6", fused(noisy.sparse, 0.6)),
                          ("clean, alpha 0.5", fused(keywords, 0.5))):
        first, mrr, n = measure(search, "test")
        print(f"{label:18}first {first}/{n}, MRR {mrr:.3f}")
