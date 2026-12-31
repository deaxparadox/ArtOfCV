from ch15_alder import Retrievers
from ch21_2_workflow import neighbourhood
from ch21_6_retrieval_over_graphs import graph, link
from ch21_alder import CHAIN, NOTES, QUESTION

LOOKUPS = [
    ("Who manages Depot B?", ["n12"]),
    ("What delayed order 1005?", ["n18"]),
    ("Who supplies the firmware of Scanner H7?", ["n09"]),
    ("Which depot does Swiftway operate from?", ["n07"]),
]
CHAINS = [
    (QUESTION, CHAIN),
    ("Who manages the depot that ships order 1002?", ["n06", "n07", "n11"]),
    ("Whose firmware runs the scanner used for order 1002?",
     ["n06", "n07", "n08", "n09"]),
    ("Who manages the depot that ships order 1004?",
     ["n13", "n14", "n02", "n12"]),
]
search = Retrievers(NOTES)


from ch21_3_building import canonical, extract

ALIAS_NOTES = {}  # merged node -> notes that justified the merge
for note, text in NOTES.items():
    found_alias = extract(text)
    if found_alias and found_alias[1] == "alias_of":
        ALIAS_NOTES.setdefault(canonical(found_alias[2]), []).append(note)


def flat(question: str, k: int = 4) -> set[str]:
    return {n for n, _ in search.dense(question, k)}


def repeated(question: str, rounds: int = 4) -> set[str]:
    found, queries = [], [question]
    for _ in range(rounds):
        new = []
        for query in queries:
            for name, _ in search.dense(query, 3):
                if name not in found:
                    found.append(name)
                    new.append(name)
        queries = [NOTES[n] for n in new]
    return set(found)


def walked(question: str, hops: int = 4) -> set[str]:
    notes = set()
    for start in link(question):
        for head, _, tail, note in neighbourhood(graph, start, hops):
            notes.add(note)
            for node in (head, tail):
                notes.update(ALIAS_NOTES.get(node, []))
    return notes


def report(label: str, fetch) -> None:
    easy = sum(set(need) <= fetch(q) for q, need in LOOKUPS)
    hard = sum(set(need) <= fetch(q) for q, need in CHAINS)
    size = sum(len(fetch(q)) for q, _ in LOOKUPS + CHAINS) / 8
    print(f"{label:11}lookups {easy}/4  chains {hard}/4  "
          f"{size:4.1f} notes")


if __name__ == "__main__":
    for label, method, settings in (("k", flat, (4, 8, 12)),
                                    ("rounds", repeated, (2, 4, 6)),
                                    ("hops", walked, (2, 3, 4, 5))):
        for value in settings:
            report(f"{label} {value}", lambda q: method(q, value))
