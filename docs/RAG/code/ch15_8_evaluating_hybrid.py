from math import comb

from ch15_4_rank_and_score_fusion import place, rrf, weighted
from ch15_alder import CHUNKS, QUESTIONS, Retrievers, content

full = Retrievers()
words = Retrievers({n: content(t) for n, t in CHUNKS.items()})


def keywords(q: str) -> list:
    return words.sparse(content(q))


METHODS = {
    "sparse": keywords,
    "dense": full.dense,
    "rrf": lambda q: rrf(keywords(q), full.dense(q)),
    "weighted": lambda q: weighted(keywords(q), full.dense(q), 0.5),
}
PLACES = {
    name: [place(search(q), gold) for q, gold, _, _ in QUESTIONS]
    for name, search in METHODS.items()
}

if __name__ == "__main__":
    print(f"{'method':10}{'hit@1':>6}{'hit@3':>6}{'MRR':>7}")
    for name, places in PLACES.items():
        first = sum(p == 1 for p in places)
        top3 = sum(0 < p <= 3 for p in places)
        mrr = sum(1 / p for p in places if p) / len(places)
        print(f"{name:10}{first:6}{top3:6}{mrr:7.3f}")

if __name__ == "__main__":
    wins = losses = 0
    for row, dense, hybrid in zip(QUESTIONS, PLACES["dense"],
                                  PLACES["weighted"]):
        if (hybrid == 1) != (dense == 1):
            wins += hybrid == 1
            losses += dense == 1
            print(f"{row[0]!r}: dense {dense}, hybrid {hybrid}")
    print(f"hybrid wins {wins}, loses {losses}")

def sign_test(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    extreme = min(wins, losses)
    tail = sum(comb(n, i) for i in range(extreme + 1)) / 2 ** n
    return min(1.0, 2 * tail)


if __name__ == "__main__":
    print(f"{wins} wins, {losses} losses: p = {sign_test(wins, losses):.2f}")
    print(f"15 wins, 5 losses: p = {sign_test(15, 5):.3f}")
