from ch19_alder import HANDBOOKS, SECTIONS, SENTENCES, words

sentences = len(SENTENCES)
sections = len(SECTIONS)
documents = len(HANDBOOKS)

PLANS = {  # (vectors, summary calls)
    "sentences only": (sentences, 0),
    "small-to-big": (sentences, 0),
    "three levels": (sentences + sections + documents, sections + documents),
    "RAPTOR, 6 then 2": (sentences + 6 + 2, 6 + 2),
}

if __name__ == "__main__":
    for name, (vectors, calls) in PLANS.items():
        print(f"{name:18}{vectors:4} vectors {calls:3} model calls")

REBUILD = {  # (vectors, summary calls) after one sentence changes
    "sentences only": (1, 0),
    "small-to-big": (1, 0),
    "three levels": (1 + 2, 2),       # its section and its document
    "RAPTOR, 6 then 2": (1 + 2, 2),   # one cluster per level, at least
}

if __name__ == "__main__":
    for name, (vectors, calls) in REBUILD.items():
        print(f"{name:18}{vectors:4} vectors {calls:3} model calls")

from ch19_1_small_to_big import complete, parents, small

if __name__ == "__main__":
    for label, fetch in (("6 sentences", lambda q: small(q, 6)),
                         ("parent of 1", lambda q: parents(q, 1)),
                         ("whole library", lambda q: list(SENTENCES))):
        covered, size = complete(fetch)
        print(f"{label:14}{covered}/6 complete {size:6.1f} words")
