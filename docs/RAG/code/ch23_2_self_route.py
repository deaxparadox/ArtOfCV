from ch19_alder import SENTENCES
from ch23_1_rag_vs_long import FULL, ask, retrieved


def self_route(question: str, answer=ask) -> tuple[str, str]:
    first = answer(question, retrieved(question))
    if "unanswerable" not in first.lower():
        return "rag", first
    return "full", answer(question, FULL)


def expected(p: float, rag: float = 0.022, full: float = 0.810) -> float:
    return rag + p * full


if __name__ == "__main__":
    for p in (0.1, 0.3, 0.7):
        print(f"{p:.0%} escalate: ${expected(p):.3f} per question")


if __name__ == "__main__":
    for question in ("Who collects faulty items?",
                     "What must an Alder customer do about damaged goods?",
                     "What is Birch's phone number?",
                     "Should the box be unopened?"):
        route, reply = self_route(question)
        print(f"{route:5}{reply[:38]!r:42}{question}")


from ch19_alder import NEEDLES, QUESTIONS

if __name__ == "__main__":
    tests = QUESTIONS + [(q, [n]) for q, n in NEEDLES]
    should = did = both = 0
    for question, need in tests:
        short = not all(SENTENCES[n] in retrieved(question) for n in need)
        escalated = self_route(question)[0] == "full"
        should += short
        did += escalated
        both += short and escalated
    print(f"should escalate {should}, did {did}, correctly {both}")
