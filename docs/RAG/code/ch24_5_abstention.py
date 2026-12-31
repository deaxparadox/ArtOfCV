from ch16_alder import CrossEncoder
from ch19_alder import NEEDLES, SENTENCES, labelled

reranker = CrossEncoder()
PASSAGES = [labelled(n) for n in SENTENCES]
ANSWERABLE = [q for q, _ in NEEDLES]
UNANSWERABLE = [
    "What is Birch's phone number?",
    "Does Alder deliver on Sundays?",
    "How much does express shipping cost?",
    "Can Alder refrigerated goods be returned?",
    "Does Birch ship medical supplies abroad?",
    "What is the weight limit for a parcel?",
]


def best(question: str) -> float:
    return max(reranker(question, PASSAGES))


if __name__ == "__main__":
    for group in (ANSWERABLE, UNANSWERABLE):
        print([round(best(q), 1) for q in group])


if __name__ == "__main__":
    yes = [best(q) for q in ANSWERABLE]
    no = [best(q) for q in UNANSWERABLE]
    for cut in (-6, -2, 0, 2, 4):
        refused = sum(s < cut for s in yes)
        answered = sum(s >= cut for s in no)
        print(f"cut {cut:3}: refused {refused}/6 answerable, "
              f"let through {answered}/6 unanswerable")


NATURAL = [
    "Can I return an opened box?",
    "How quickly must I complain about damage?",
    "When will I get my money back?",
    "Who picks up broken items?",
]

if __name__ == "__main__":
    print([round(best(q), 1) for q in NATURAL])
