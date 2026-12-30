from ch15_alder import CHUNKS, Retrievers, content


def candidates(sparse: list, dense: list) -> dict[str, dict[str, float]]:
    found: dict[str, dict[str, float]] = {}
    for source, hits in (("sparse", sparse), ("dense", dense)):
        for name, score in hits:
            found.setdefault(name, {})[source] = score
    return found

if __name__ == "__main__":
    r = Retrievers()
    question = "who is allowed to drive the lift truck"
    merged = candidates(r.sparse(question, 3), r.dense(question, 3))
    for name, scores in merged.items():
        rounded = {s: round(v, 2) for s, v in scores.items()}
        print(f"{name:9}{rounded}")

def added(merged: dict) -> list[tuple[str, float]]:
    totals = {name: sum(s.values()) for name, s in merged.items()}
    return sorted(totals.items(), key=lambda item: -item[1])


if __name__ == "__main__":
    print([(n, round(s, 2)) for n, s in added(merged)[:3]])

if __name__ == "__main__":
    print(content(question))
    clean = Retrievers({n: content(t) for n, t in CHUNKS.items()})

    def keywords(q: str, k: int = 10):
        return clean.sparse(content(q), k)

    for q in [question, "E-4022", "how long to send something back"]:
        print(q, "->", [n for n, _ in keywords(q, 3)])

if __name__ == "__main__":
    merged = candidates(keywords(question, 3), r.dense(question, 3))
    print([(n, round(s, 2)) for n, s in added(merged)[:3]])
