from ch15_4_rank_and_score_fusion import rrf
from ch15_alder import Retrievers, content

CHUNKS = {
    "h1": "Orders close at 15:30 for same-day dispatch.",
    "h2": "Orders close at 17:00 for same-day dispatch.",
    "h3": "Orders close at 13:00.",
    "h4": "Orders close at 09:00.",
    "h5": "The carrier collects loaded vans at 17:00.",
}
QUESTIONS = {
    "Depot A weekday cutoff": "h1",
    "Depot B weekday cutoff": "h2",
    "Depot A holiday cutoff": "h3",
}


def build(chunks: dict):
    plain = Retrievers(chunks)
    words = Retrievers({n: content(t) for n, t in chunks.items()})
    return plain.dense, lambda q: words.sparse(content(q))


def show(label: str, chunks: dict) -> None:
    dense, sparse = build(chunks)
    print(label)
    for question, needed in QUESTIONS.items():
        print(f"  {question:24}want {needed}: "
              f"sparse {[n for n, _ in sparse(question)][:3]} "
              f"dense {[n for n, _ in dense(question)][:1]}")


if __name__ == "__main__":
    show("without context", CHUNKS)

CONTEXT = {
    "h1": "Depot A, weekdays.",
    "h2": "Depot B, weekdays.",
    "h3": "Depot A, published holidays.",
    "h4": "Bulk freight desk, Fridays.",
    "h5": "Carrier pickup.",
}
IN_CONTEXT = {n: f"{CONTEXT[n]} {t}" for n, t in CHUNKS.items()}

if __name__ == "__main__":
    show("with context", IN_CONTEXT)

if __name__ == "__main__":
    dense, sparse = build(IN_CONTEXT)
    for question, needed in QUESTIONS.items():
        top = rrf(sparse(question), dense(question))[0][0]
        print(f"{question:24}want {needed}, fused {top}")
