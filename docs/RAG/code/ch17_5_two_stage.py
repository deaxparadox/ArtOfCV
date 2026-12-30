from ch17_alder import CHUNKS, QUESTIONS, ColBERT, Retrievers, maxsim

first_stage = Retrievers()
model = ColBERT()
STORE = {n: model.passage(t)[1] for n, t in CHUNKS.items()}


def search(question: str, n: int) -> list[str]:
    names = [name for name, _ in first_stage.dense(question, n)]
    query = model.query(question)[1]
    return sorted(names, key=lambda name: -maxsim(query, STORE[name]))

if __name__ == "__main__":
    for n in (1, 2, 3, 5, 18):
        fetched = first = 0
        for question, needed, _, _ in QUESTIONS:
            ranked = search(question, n)
            fetched += needed in ranked
            first += ranked[0] == needed
        print(f"N {n:2}: fetched {fetched}/18, first {first}/18")
