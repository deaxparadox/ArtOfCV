import time

from ch16_alder import CrossEncoder
from ch17_alder import CHUNKS, QUESTIONS, ColBERT, Retrievers, maxsim

dense = Retrievers()
late = ColBERT()
cross = CrossEncoder()
NAMES, TEXTS = list(CHUNKS), list(CHUNKS.values())
INDEX = [late.passage(text)[1] for text in TEXTS]


def best_dense(question: str) -> str:
    return dense.dense(question, 1)[0][0]


def best_late(question: str) -> str:
    query = late.query(question)[1]
    scores = [maxsim(query, passage) for passage in INDEX]
    return NAMES[scores.index(max(scores))]


def best_cross(question: str) -> str:
    scores = cross(question, TEXTS)
    return NAMES[scores.index(max(scores))]

if __name__ == "__main__":
    for label, best in (("bi-encoder", best_dense),
                        ("late", best_late),
                        ("cross-encoder", best_cross)):
        right = sum(best(q) == gold for q, gold, _, _ in QUESTIONS)
        start = time.perf_counter()
        for _ in range(5):
            best("Depot A holiday cutoff")
        ms = (time.perf_counter() - start) * 200
        print(f"{label:14}first {right}/18   {ms:4.0f} ms per question")
