PASSAGES = {
    "forklift": {"forklift": 2.0, "certified": 1.2, "staff": 0.8,
                 "drive": 0.9, "lift": 1.1, "truck": 1.0},
    "carrier": {"carrier": 1.8, "vans": 1.3, "collects": 0.9,
                "truck": 0.7, "pickup": 1.0},
    "visitor": {"visitors": 1.7, "reception": 1.1, "vest": 1.0,
                "allowed": 0.5},
}

def build_index(passages: dict) -> dict[str, list[tuple[str, float]]]:
    index: dict[str, list[tuple[str, float]]] = {}
    for name, weights in passages.items():
        for term, weight in weights.items():
            index.setdefault(term, []).append((name, weight))
    return index

def search(index: dict, query: dict[str, float]) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for term, query_weight in query.items():
        for name, weight in index.get(term, []):
            scores[name] = scores.get(name, 0.0) + query_weight * weight
    return sorted(scores.items(), key=lambda item: -item[1])

INDEX = build_index(PASSAGES)
QUERY = {"drive": 1.0, "lift": 1.2, "truck": 1.0, "allowed": 0.6}

for name, score in search(INDEX, QUERY):
    print(f"{score:.2f}  {name}")

literal = {
    name: {t: w for t, w in weights.items()
           if t not in {"drive", "lift", "truck"}}
    for name, weights in PASSAGES.items()
}
print(search(build_index(literal), QUERY))
