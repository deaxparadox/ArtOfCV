from ch15_alder import CHUNKS, Retrievers, content


def rrf(*lists: list, k: int = 60) -> list[tuple[str, float]]:
    totals: dict[str, float] = {}
    for hits in lists:
        for rank, (name, _) in enumerate(hits, start=1):
            totals[name] = totals.get(name, 0.0) + 1 / (k + rank)
    return sorted(totals.items(), key=lambda item: (-item[1], item[0]))

def place(hits: list, name: str) -> int:
    names = [n for n, _ in hits]
    return names.index(name) + 1 if name in names else 0


if __name__ == "__main__":
    r = Retrievers()
    clean = Retrievers({n: content(t) for n, t in CHUNKS.items()})

    def keywords(q: str) -> list:
        return clean.sparse(content(q))

    q = "who is allowed to drive the lift truck"
    print("noisy sparse:", place(rrf(r.sparse(q), r.dense(q)), "forklift"))
    print("clean sparse:", place(rrf(keywords(q), r.dense(q)), "forklift"))

def min_max(hits: list) -> dict[str, float]:
    if not hits:
        return {}
    values = [score for _, score in hits]
    low, span = min(values), max(values) - min(values)
    return {n: (s - low) / span if span else 1.0 for n, s in hits}

def weighted(sparse: list, dense: list, alpha: float) -> list:
    s, d = min_max(sparse), min_max(dense)
    totals = {
        n: alpha * d.get(n, 0.0) + (1 - alpha) * s.get(n, 0.0)
        for n in [*d, *s]
    }
    return sorted(totals.items(), key=lambda item: (-item[1], item[0]))

if __name__ == "__main__":
    q = "E-4022"
    print("dense :", [(n, round(s, 2)) for n, s in r.dense(q, 2)])
    print("fused :", [(n, round(s, 2)) for n, s in
                     weighted(keywords(q), r.dense(q), 0.5)[:2]])

if __name__ == "__main__":
    q = "when do the lorries get picked up"
    for name, hits in (("noisy", r.sparse(q, 2)), ("clean", keywords(q))):
        print(name, [(n, round(s, 2)) for n, s in hits], min_max(hits))
