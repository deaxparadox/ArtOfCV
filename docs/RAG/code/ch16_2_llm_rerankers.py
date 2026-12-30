import re

from ch13_2_wiring_the_rag_pipeline import FlanGenerator
from ch16_alder import CHUNKS

llm = FlanGenerator()


def pointwise(question: str, name: str) -> str:
    return llm(f"Passage: {CHUNKS[name]}\nQuestion: {question}\n"
               "Does the passage answer the question? yes or no:")


if __name__ == "__main__":
    question = "Depot A holiday cutoff"
    for name in ("A-holiday", "A-weekday", "B-weekday", "late"):
        print(f"{name:10}{pointwise(question, name)}")

def prefer(question: str, first: str, second: str) -> str:
    answer = llm(f"Question: {question}\n"
                 f"Passage A: {CHUNKS[first]}\n"
                 f"Passage B: {CHUNKS[second]}\n"
                 "Which passage answers the question better, A or B?")
    return {"A": first, "B": second}.get(answer.strip()[:1], "")


if __name__ == "__main__":
    for question, x, y in (
            ("Depot A holiday cutoff", "A-holiday", "A-weekday"),
            ("who is allowed to drive the lift truck", "forklift", "carrier")):
        print(question)
        print("  shown", x, "first ->", prefer(question, x, y))
        print("  shown", y, "first ->", prefer(question, y, x))

def pairwise(question: str, names: list[str]) -> list[str]:
    wins = {name: 0.0 for name in names}
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            a, b = prefer(question, x, y), prefer(question, y, x)
            if a == b and a:
                wins[a] += 1
            else:
                wins[x] += 0.5
                wins[y] += 0.5
    print("wins:", wins)
    return sorted(names, key=lambda n: -wins[n])


if __name__ == "__main__":
    print(pairwise("Depot A holiday cutoff",
                   ["A-weekday", "late", "A-holiday"]))

def listwise(question: str, names: list[str]) -> tuple[str, list[str]]:
    shown = "".join(f"[{i}] {CHUNKS[n]}\n" for i, n in enumerate(names, 1))
    reply = llm(f"Question: {question}\n{shown}"
                "Rank the passages from most to least relevant. "
                "Answer with numbers:")
    picked = []
    for token in re.findall(r"\d+", reply):
        index = int(token) - 1
        if 0 <= index < len(names) and names[index] not in picked:
            picked.append(names[index])
    return reply, picked + [n for n in names if n not in picked]


if __name__ == "__main__":
    for names in (["A-weekday", "late", "A-holiday"],
                  ["A-holiday", "late", "A-weekday"]):
        print(listwise("Depot A holiday cutoff", names))
