from ch19_alder import (PATHS, QUESTIONS, SECTIONS, SENTENCES, Hybrid,
                        labelled, words)

small = Hybrid({name: labelled(name) for name in SENTENCES})


def complete(fetch) -> tuple[int, float]:
    """Questions fully covered, and words sent per question."""
    results = [fetch(question) for question, _ in QUESTIONS]
    covered = sum(set(needed) <= set(got)
                  for got, (_, needed) in zip(results, QUESTIONS))
    return covered, sum(map(words, results)) / len(results)


if __name__ == "__main__":
    for k in (1, 3, 6):
        covered, size = complete(lambda q: small(q, k))
        print(f"sentences k={k}: {covered}/6 complete, {size:4.1f} words")

bare = Hybrid(SENTENCES)

if __name__ == "__main__":
    for k in (1, 3, 6):
        covered, _ = complete(lambda q: bare(q, k))
        print(f"no headings, k={k}: {covered}/6 complete")

def parents(question: str, k: int) -> list[str]:
    sections = []
    for hit in small(question, k):
        section = " > ".join(PATHS[hit])
        if section not in sections:
            sections.append(section)
    return [name for section in sections for name in SECTIONS[section]]


if __name__ == "__main__":
    question = QUESTIONS[3][0]
    print(question)
    print(" hit    ", small(question, 1))
    print(" returns", parents(question, 1))
    covered, size = complete(lambda q: parents(q, 1))
    print(f"parent of 1 hit: {covered}/6 complete, {size:4.1f} words")

from ch15_alder import Retrievers

PREAMBLE = "The warehouse team records each step in the daily log. " * 30

if __name__ == "__main__":
    whole = {path: " ".join(SENTENCES[i] for i in ids)
             for path, ids in SECTIONS.items() if path.startswith("Alder")}
    medical = "Alder handbook > Returns > Medical supplies"
    padded = {**whole, medical: PREAMBLE + whole[medical]}
    for label, texts in (("as written", whole), ("padded", padded)):
        print(label)
        found = Retrievers(texts).dense("Can medical supplies be returned?", 3)
        for path, score in found:
            print(f"  {score:.2f}  {path}")

def window(question: str, k: int, radius: int = 1) -> list[str]:
    chosen = []
    for hit in small(question, k):
        siblings = SECTIONS[" > ".join(PATHS[hit])]
        at = siblings.index(hit)
        for name in siblings[max(0, at - radius):at + radius + 1]:
            if name not in chosen:
                chosen.append(name)
    return chosen


if __name__ == "__main__":
    for radius in (1, 2):
        covered, size = complete(lambda q: window(q, 1, radius))
        print(f"radius {radius}: {covered}/6 complete, {size:4.1f} words")
