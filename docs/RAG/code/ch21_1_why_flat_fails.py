from ch15_alder import Retrievers
from ch21_alder import CHAIN, NOTES, QUESTION

search = Retrievers(NOTES)

if __name__ == "__main__":
    for name, score in search.dense(QUESTION, 3):
        print(f"{score:.2f}  {NOTES[name]}")


if __name__ == "__main__":
    for label, find in (("dense", search.dense), ("keyword", search.sparse)):
        ranked = [n for n, _ in find(QUESTION, len(NOTES))]
        for note in CHAIN:
            place = ranked.index(note) + 1 if note in ranked else "none"
            print(f"{label:8}{str(place):5} {NOTES[note]}")


from collections import Counter


def cause(text: str) -> str:
    return text.split("delayed by ")[1].rstrip(".")


if __name__ == "__main__":
    ask = "What are the main causes of delay?"
    top = [NOTES[n] for n, _ in search.dense(ask, 3)]
    every = [t for t in NOTES.values() if "delayed by" in t]
    print("top three:", Counter(cause(t) for t in top).most_common())
    print("all notes:", Counter(cause(t) for t in every).most_common())
