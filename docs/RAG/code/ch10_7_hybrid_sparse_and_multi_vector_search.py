from collections import defaultdict

from ch10_1_exact_vector_search import Vector, dot


def fuse(*rankings: list[str]) -> list[str]:
    scores = defaultdict(float)
    for ranking in rankings:
        for position, name in enumerate(ranking, start=1):
            scores[name] += 1 / (10 + position)
    return sorted(scores, key=lambda name: (-scores[name], name))


def maxsim(query: list[Vector], passage: list[Vector]) -> float:
    return sum(max(dot(q, p) for p in passage) for q in query)


if __name__ == "__main__":
    lexical = ["reset", "jam"]
    dense = ["offline", "reset"]
    candidates = fuse(lexical, dense)
    assert candidates == ["reset", "offline", "jam"]
    print("Fused candidates:", candidates)

    query = [(1.0, 0.0), (0.0, 1.0)]
    token_vectors = {
        "reset": [(1.0, 0.0), (0.0, 1.0)],
        "offline": [(0.6, 0.8)],
        "jam": [(1.0, 0.0)],
    }
    scores = {name: maxsim(query, token_vectors[name]) for name in candidates}
    assert scores == {"reset": 2.0, "offline": 1.4, "jam": 1.0}
    reranked = sorted(scores, key=lambda name: (-scores[name], name))
    for name in reranked:
        print(f"{name}: MaxSim={scores[name]:.1f}")
