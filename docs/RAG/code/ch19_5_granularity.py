from ch19_1_small_to_big import parents, small
from ch19_4_navigation import subtree
from ch19_alder import QUESTIONS, words

returns = "Alder handbook > Returns"
CASES = {
    "fact": QUESTIONS[5],
    "rule": QUESTIONS[0],
    "list": ("List every Alder returns rule.", subtree(returns)),
}
SIZES = {
    "sentence": lambda q: small(q, 1),
    "section": lambda q: parents(q, 1),
    "chapter": lambda q: subtree(chapter_of(small(q, 1)[0])),
}


def chapter_of(name: str) -> str:
    from ch19_alder import PATHS
    return " > ".join(PATHS[name][:2])


def score(fetch, case) -> str:
    question, needed = case
    got = fetch(question)
    mark = "ok  " if set(needed) <= set(got) else "MISS"
    return f"{mark}{words(got):3}w"


if __name__ == "__main__":
    print(f"{'':10}" + "".join(f"{kind:>10}" for kind in CASES))
    for size, fetch in SIZES.items():
        print(f"{size:10}" + "".join(
            f"{score(fetch, case):>10}" for case in CASES.values()))

import re


def route(question: str) -> str:
    q = question.lower()
    if re.search(r"\b(every|all|list)\b", q):
        return "chapter"
    if q.startswith(("how long", "how many", "who ", "when ")):
        return "sentence"
    return "section"


if __name__ == "__main__":
    late = ("When is Alder's cutoff for refrigerated goods?", QUESTIONS[0][1])
    for question, needed in [*CASES.values(), QUESTIONS[2], late]:
        size = route(question)
        print(f"{size:9}{score(SIZES[size], (question, needed))}  {question}")

from ch19_alder import PATHS, SECTIONS


def auto_merge(question: str, k: int = 4, enough: int = 2) -> list[str]:
    hits = small(question, k)
    out = []
    for hit in hits:
        section = " > ".join(PATHS[hit])
        together = sum(" > ".join(PATHS[h]) == section for h in hits)
        for name in SECTIONS[section] if together >= enough else [hit]:
            if name not in out:
                out.append(name)
    return out


if __name__ == "__main__":
    for kind, case in CASES.items():
        print(f"{kind:5}{score(auto_merge, case)}")
    covered = sum(set(n) <= set(auto_merge(q)) for q, n in QUESTIONS)
    print(f"six questions: {covered}/6")

def merge_by_share(question: str, k: int = 4) -> list[str]:
    hits = small(question, k)
    out = []
    for hit in hits:
        siblings = SECTIONS[" > ".join(PATHS[hit])]
        share = sum(h in siblings for h in hits) / len(siblings)
        for name in siblings if share > 0.5 else [hit]:
            if name not in out:
                out.append(name)
    return out


if __name__ == "__main__":
    for label, fetch in (("count of 2", auto_merge),
                         ("share > half", merge_by_share),
                         ("parent of 1", SIZES["section"])):
        covered = sum(set(n) <= set(fetch(q)) for q, n in QUESTIONS)
        size = sum(words(fetch(q)) for q, _ in QUESTIONS) / len(QUESTIONS)
        print(f"{label:13}{covered}/6 complete {size:5.1f} words")
