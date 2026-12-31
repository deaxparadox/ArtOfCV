from ch23_3_selection import TESTS, covered, search, section
from ch19_alder import SENTENCES

if __name__ == "__main__":
    question, need = TESTS[3]
    ranking = search(question, len(SENTENCES))
    print(question)
    print("needed sentences at ranks", [ranking.index(n) + 1 for n in need])


from ch16_alder import CrossEncoder
from ch19_alder import labelled

reranker, NAMES = CrossEncoder(), list(SENTENCES)


def fixed(k: int):
    return lambda question: search(question, k)


def expanded(k: int):
    return lambda question: list(dict.fromkeys(
        n for top in search(question, k) for n in section(top)))


def margin(width: float):
    def select(question: str) -> list[str]:
        scores = reranker(question, [labelled(n) for n in NAMES])
        best = max(scores)
        return [n for n, s in zip(NAMES, scores) if s >= best - width]
    return select


if __name__ == "__main__":
    for label, make, settings in (("top k", fixed, (1, 3, 5, 8, 11)),
                                  ("sections of top", expanded, (1, 2, 3)),
                                  ("margin", margin, (1, 3, 5, 8, 9))):
        for value in settings:
            hits, size = covered(make(value))
            print(f"{label:16}{value:2}  {hits:2}/12  {size:5.1f} words")


SECOND = [
    ("How fast must Birch damage be reported?", ["birch/13"]),
    ("What should Alder customers keep until a claim is closed?",
     ["alder/15"]),
    ("Do Birch returns need a label?", ["birch/08"]),
    ("When does Birch pay refunds?", ["birch/09"]),
    ("Are online orders taken on Birch holidays?", ["birch/05", "birch/06"]),
    ("Is anything shipped on Alder holidays?", ["alder/05"]),
    ("Can medical supplies go back to Birch?", ["birch/10", "birch/11"]),
    ("What happens to a late Alder order on a weekday?", ["alder/01"]),
    ("May I send damaged goods back to Birch straight away?", ["birch/15"]),
    ("Does the Alder weekday cutoff cover cold goods?",
     ["alder/02", "alder/03"]),
]

if __name__ == "__main__":
    for label, select in (("top 8", fixed(8)), ("section of top 1", expanded(1)),
                          ("margin 5", margin(5))):
        got = [(select(q), need) for q, need in SECOND]
        hits = sum(set(need) <= set(chosen) for chosen, need in got)
        print(f"{label:18}{hits:2}/10")
