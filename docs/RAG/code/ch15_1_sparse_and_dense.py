from ch15_alder import QUESTIONS, Retrievers


def rank(hits: list[tuple[str, float]], needed: str) -> int:
    names = [name for name, _ in hits]
    return names.index(needed) + 1 if needed in names else 0

if __name__ == "__main__":
    r = Retrievers()
    for name, search in (("dense", r.dense), ("sparse", r.sparse)):
        hits = search("E-4022", 2)
        print(name, [(n, round(s, 2)) for n, s in hits])

if __name__ == "__main__":
    question = "who is allowed to drive the lift truck"
    for name, search in (("dense", r.dense), ("sparse", r.sparse)):
        hits = search(question, 2)
        print(name, [(n, round(s, 2)) for n, s in hits])

if __name__ == "__main__":
    for kind in ("exact", "paraphrase", "mixed"):
        group = [row for row in QUESTIONS if row[2] == kind]
        counts = []
        for search in (r.dense, r.sparse):
            first = sum(rank(search(q), gold) == 1 for q, gold, _, _ in group)
            counts.append(first)
        print(f"{kind:11}{len(group)} questions: "
              f"dense {counts[0]}, sparse {counts[1]}")
