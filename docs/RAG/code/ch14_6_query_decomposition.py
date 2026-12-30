import re

from ch14_alder import CHUNKS, Search

search = Search()


def best(query: str) -> str:
    return search(query, k=1)[0][0]


question = ("For an order from Bay 7 on a published holiday, "
            "can it leave the same day?")
for name, score in search(question, k=3):
    print(f"{score:.3f}  {name}")

SUB_QUESTIONS = [
    "My parcel arrived crushed. What should I do?",
    "How long do I have to send a parcel back?",
]
print([best(sub) for sub in SUB_QUESTIONS])

PLAN = [
    "Which depot processes orders from Bay 7?",
    "Does {depot} dispatch on published holidays?",
]

def depot_from(chunk: str, bay: str) -> str | None:
    found = re.fullmatch(
        rf"Orders from {bay} are processed by (Depot [A-Z])\.", chunk
    )
    return found[1] if found else None

def answer(plan: list[str], bay: str) -> list[str]:
    route = best(plan[0])
    depot = depot_from(CHUNKS[route], bay)
    if depot is None:
        return []
    policy = best(plan[1].format(depot=depot))
    if not CHUNKS[policy].startswith(depot):
        return []
    return [route, policy]


evidence = answer(PLAN, "Bay 7")
for name in evidence:
    print(f"{name}: {CHUNKS[name]}")

print(answer(["Which depot processes orders from Bay 9?", PLAN[1]],
             "Bay 9"))
