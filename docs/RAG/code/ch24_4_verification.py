from ch24_alder import SOURCES, Entailment

entail = Entailment()
CLAIMS = [  # claim, supported by the sources?
    ("Refrigerated goods must be ordered before 12:00.", True),
    ("Weekday orders are accepted until 15:30 for same-day dispatch.", True),
    ("The order desk closes at 1 pm on published holidays.", True),
    ("Delivered goods may be sent back for up to 30 days.", True),
    ("Refunds are paid within 10 days of receipt.", True),
    ("A non-refrigerated weekday order placed at 14:00 is in time "
     "for same-day dispatch.", True),
    ("Returns are accepted for 30 days if the box is unopened.", True),
    ("Refrigerated goods can be ordered until 15:30.", False),
    ("Alder accepts orders until 15:30 every day.", False),
    ("Opened boxes can be returned.", False),
    ("Returns are accepted for 60 days.", False),
    ("Orders are shipped on published holidays.", False),
    ("Refunds are paid within 10 days of the order.", False),
]


def support(claim: str) -> float:
    return max(entail(text, claim)["entailment"] for text in SOURCES.values())


SCORES = [(support(claim), truth, claim) for claim, truth in CLAIMS]

if __name__ == "__main__":
    for threshold in (0.3, 0.5, 0.9):
        wrong_ok = sum(s >= threshold and not t for s, t, _ in SCORES)
        right_no = sum(s < threshold and t for s, t, _ in SCORES)
        print(f"threshold {threshold}: false claims passed {wrong_ok}/6, "
              f"true claims rejected {right_no}/7")


if __name__ == "__main__":
    for s, truth, claim in SCORES:
        if (s >= 0.5) != truth:
            print(f"{s:.2f} supported={truth!s:5} {claim}")


import re


def numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?::\d+)?", text))


def strict(claim: str) -> bool:
    return any(numbers(claim) <= numbers(text)
               and entail(text, claim)["entailment"] >= 0.5
               for text in SOURCES.values())


if __name__ == "__main__":
    wrong_ok = sum(strict(c) and not t for c, t in CLAIMS)
    right_no = sum(not strict(c) and t for c, t in CLAIMS)
    print(f"with number rule: passed {wrong_ok}/6, rejected {right_no}/7")


def review(answer: str, threshold: float = 0.5) -> list[tuple[str, str]]:
    sentences = re.split(r"(?<=\.)\s+", answer.strip())
    return [("keep" if support(s) >= threshold else "CHECK", s)
            for s in sentences]


if __name__ == "__main__":
    draft = ("Refrigerated goods must be ordered before 12:00. "
             "Returns are accepted for 60 days.")
    for verdict, sentence in review(draft):
        print(f"{verdict:6}{sentence}")


from itertools import combinations


def support_pairs(claim: str) -> float:
    pairs = [f"{a} {b}" for a, b in combinations(SOURCES.values(), 2)]
    return max(support(claim),
               *(entail(p, claim)["entailment"] for p in pairs))


if __name__ == "__main__":
    scores = [(support_pairs(c), t) for c, t in CLAIMS]
    print("passed", sum(s >= 0.5 and not t for s, t in scores), "/ 6",
          " rejected", sum(s < 0.5 and t for s, t in scores), "/ 7")
