from ch14_alder import Search

search = Search()


def show(text: str) -> None:
    print(text)
    print("  ", [(name, round(score, 3)) for name, score in search(text, k=2)])


show("my box got squashed")

show("If your parcel arrives damaged, photograph it "
     "before you open a claim.")

show("can Depot A send my part on a holiday")
show("On published holidays, Depot A accepts orders until 09:00.")
show("On published holidays, Depot A accepts orders until 13:00.")

show("Depot A does not dispatch on published holidays.")

def rrf(rankings: list[list[str]]) -> list[str]:
    totals: dict[str, float] = {}
    for names in rankings:
        for rank, name in enumerate(names, start=1):
            totals[name] = totals.get(name, 0.0) + 1 / (60 + rank)
    return sorted(totals, key=lambda name: (-totals[name], name))


def hyde_search(question: str, hypothetical: str) -> list[str]:
    lists = [
        [name for name, _ in search(text, k=4)]
        for text in (question, hypothetical)
    ]
    return rrf(lists)[:2]


question = "what time do Depot A orders close"
guess = "Depot A published holiday orders close at 12:00."
show(question)
show(guess)
print(hyde_search(question, guess))
