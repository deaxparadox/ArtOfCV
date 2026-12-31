from ch4_2_from_counts_to_transformers import MiniLMEncoder

SOURCES = {
    "database": "Status, dates, amounts and counts for orders and claims.",
    "handbook": "Company rules: deadlines, refunds, how to make a claim.",
    "rates": "Price and transit days to send a parcel by zone and weight.",
    "tracking": "Where a parcel is right now, live from the carrier.",
}
QUESTIONS = [  # question, sources needed
    ("how many Alder shipments were late in November", {"database"}),
    ("what is the deadline for a late parcel claim", {"handbook"}),
    ("price of 8 kg to the Islands", {"rates"}),
    ("where is parcel 1003 right now", {"tracking"}),
    ("total refunds paid to Ivo", {"database"}),
    ("is my order 1004 eligible for a refund", {"database", "handbook"}),
]

encoder = MiniLMEncoder()
described = encoder.encode(list(SOURCES.values()))


def by_description(question: str, k: int = 1) -> set[str]:
    scores = described @ encoder.encode([question])[0]
    best = sorted(zip(SOURCES, scores), key=lambda pair: -pair[1])[:k]
    return {name for name, _ in best}


if __name__ == "__main__":
    for question, needed in QUESTIONS:
        chosen = by_description(question)
        if not needed <= chosen:
            print(f"{question!r}\n   chose {sorted(chosen)}")
    for k in (1, 2, 3):
        covered = sum(n <= by_description(q, k) for q, n in QUESTIONS)
        print(f"top {k}: covered {covered}/{len(QUESTIONS)}")


import re

RULES = [
    (r"\b(order|parcel)\s+\d{4}\b", {"database", "tracking"}),
    (r"\b(how many|total|list|which orders)\b", {"database"}),
    (r"\b(refund\w*|claim|policy|deadline)\b", {"handbook"}),
    (r"\b(price|cost|zone|kg)\b", {"rates"}),
]


def by_rules(question: str) -> set[str]:
    chosen = set()
    for pattern, names in RULES:
        if re.search(pattern, question.lower()):
            chosen |= names
    return chosen or set(SOURCES)


def report(route, questions) -> None:
    covered = sum(needed <= route(q) for q, needed in questions)
    called = sum(len(route(q)) for q, _ in questions) / len(questions)
    print(f"covered {covered}/{len(questions)}, "
          f"{called:.1f} sources per question")


if __name__ == "__main__":
    report(by_rules, QUESTIONS)


UNSEEN = [
    ("did my box arrive, number 1004", {"database"}),
    ("what do I owe for shipping 5 kg south", {"rates"}),
    ("what happens if my delivery is late", {"handbook"}),
    ("count of Birch claims this month", {"database"}),
]

if __name__ == "__main__":
    report(by_rules, UNSEEN)
    for question, _ in UNSEEN:
        print(f"{len(by_rules(question))}  {question}")


import asyncio

from ch20_3_heterogeneous_sources import (handbook, help_search,
                                          SourceDown, tracking)


async def slow_tracking():
    await asyncio.sleep(5)
    return tracking(1004, "alder")


async def fan_out(calls: dict, deadline: float = 0.5) -> tuple[dict, list]:
    async def one(name, call):
        try:
            return name, await asyncio.wait_for(call(), deadline), None
        except (OSError, SourceDown) as error:
            return name, [], type(error).__name__

    done = await asyncio.gather(*(one(n, c) for n, c in calls.items()))
    results = {name: found for name, found, _ in done}
    failed = [f"{name}: {why}" for name, _, why in done if why]
    return results, failed


ASK = "How do I get a refund for a late parcel?"


def quick(function, *args):
    async def call():
        return function(*args)
    return call


if __name__ == "__main__":
    results, failed = asyncio.run(fan_out({
        "handbook": quick(handbook, ASK, "alder"),
        "help": quick(help_search, ASK),
        "tracking": slow_tracking,
    }))
    print({name: [e.ref for e in found] for name, found in results.items()})
    print("failed:", failed)


from ch20_3_heterogeneous_sources import DB, INDEX

if __name__ == "__main__":
    for name, score in INDEX.dense(ASK, 2):
        print(f"cosine {score:8.3f}  {name}")
    for ref, score in DB.execute(
            "SELECT ref, bm25(help) FROM help WHERE help MATCH "
            "'refund OR late OR parcel' ORDER BY bm25(help) LIMIT 2"):
        print(f"bm25   {score:8.3f}  {ref}")


from ch16_alder import CrossEncoder


def rrf(lists: list[list[str]], k: int = 60) -> list[str]:
    total = {}
    for ranked in lists:
        for place, ref in enumerate(ranked, 1):
            total[ref] = total.get(ref, 0) + 1 / (k + place)
    return sorted(total, key=lambda ref: (-total[ref], ref))


if __name__ == "__main__":
    found = [handbook(ASK, "alder"), help_search(ASK)]
    print("turns :", rrf([[e.ref for e in items] for items in found]))
    pool = [e for items in found for e in items]
    scores = CrossEncoder()(ASK, [e.text for e in pool])
    for e, score in sorted(zip(pool, scores), key=lambda p: -p[1]):
        print(f"{score:6.1f}  {e.ref}")
