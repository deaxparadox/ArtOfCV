from ch14_alder import Search

ORIGINAL = "till what time can I send stuff out today from A"
VARIANTS = [
    "Depot A same-day dispatch order cutoff",
    "Depot A latest order time",
]

search = Search()


def ranking(query: str) -> list[str]:
    return [name for name, _ in search(query, k=4)]


for query in [ORIGINAL, *VARIANTS]:
    print(query)
    print("  ", ranking(query))

for query in [ORIGINAL, VARIANTS[0]]:
    name, score = search(query, k=2)[1]
    print(f"second place: {name} {score:.3f}")

def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    totals: dict[str, float] = {}
    for names in rankings:
        for rank, name in enumerate(names, start=1):
            totals[name] = totals.get(name, 0.0) + 1 / (k + rank)
    return sorted(totals.items(), key=lambda item: (-item[1], item[0]))

lists = [ranking(query) for query in [ORIGINAL, *VARIANTS]]
for name, total in rrf(lists)[:3]:
    print(f"{total:.4f}  {name}")

DRIFTED = [
    "When does the van leave Depot A?",
    "What time does the carrier van collect from Depot A?",
]
for query in DRIFTED:
    print(ranking(query)[:2])

for name, total in rrf([ranking(q) for q in [ORIGINAL, *DRIFTED]])[:3]:
    print(f"{total:.4f}  {name}")

best: dict[str, float] = {}
for query in [ORIGINAL, *DRIFTED]:
    for name, score in search(query, k=4):
        best[name] = max(best.get(name, 0.0), score)
for name in sorted(best, key=best.get, reverse=True)[:2]:
    print(f"{best[name]:.3f}  {name}")

for name, total in rrf([ranking(q) for q in DRIFTED])[:2]:
    print(f"{total:.4f}  {name}")
