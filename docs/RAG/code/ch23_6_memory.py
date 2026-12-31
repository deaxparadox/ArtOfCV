from ch15_alder import Retrievers

REMARKS = {"old": "I work on Alder orders.",
           "new": "I have moved to Birch orders now.",
           "style": "I prefer short answers."}

if __name__ == "__main__":
    index = Retrievers(REMARKS)
    for name, score in index.dense("Which orders do I work on?", 3):
        print(f"{score:.3f}  {REMARKS[name]}")


from datetime import date

MEMORY: dict[tuple[str, str], list[tuple[date, str]]] = {}


def remember(user: str, slot: str, value: str, when: date) -> None:
    MEMORY.setdefault((user, slot), []).append((when, value.lower()))


def recall(user: str, slot: str) -> str | None:
    history = MEMORY.get((user, slot))
    return history[-1][1] if history else None


def forget(user: str, slot: str) -> None:
    MEMORY.pop((user, slot), None)


if __name__ == "__main__":
    remember("u1", "company", "alder", date(2026, 3, 1))
    remember("u1", "company", "Birch", date(2026, 3, 1))  # same day
    print(recall("u1", "company"), recall("u2", "company"))


from ch19_alder import SENTENCES, Hybrid, labelled

search = Hybrid({n: labelled(n) for n in SENTENCES})


def evidence(user: str, question: str, k: int = 2) -> list[str]:
    named = [c for c in ("alder", "birch") if c in question.lower()]
    company = named[0] if len(named) == 1 else recall(user, "company")
    ranked = search(question, len(SENTENCES))
    return [n for n in ranked
            if company is None or n.startswith(company)][:k]


if __name__ == "__main__":
    question = "When does the order desk close on holidays?"
    for user in ("u1", "u2"):
        print(user, [SENTENCES[n] for n in evidence(user, question)])
    print([n.split("/")[0]
           for n in evidence("u1", "When does Alder close on holidays?")])
