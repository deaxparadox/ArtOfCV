import numpy as np
from ch19_alder import NEEDLES, SENTENCES, Hybrid, labelled
from ch15_alder import Retrievers

names = list(SENTENCES)
encoder = Retrievers(SENTENCES).encoder


def cluster(texts: list[str], count: int) -> list[list[int]]:
    vectors = encoder.encode(texts)
    groups = [[i] for i in range(len(texts))]
    while len(groups) > count:
        _, a, b = max(
            (float(np.mean(vectors[x] @ vectors[y].T)), i, j)
            for i, x in enumerate(groups)
            for j, y in enumerate(groups) if i < j)
        groups[a] += groups.pop(b)
    return groups

if __name__ == "__main__":
    texts = [labelled(n) for n in names]
    groups = cluster(texts, 6)
    for group in groups:
        docs = sorted({names[i].split("/")[0] for i in group})
        print(f"{len(group):2} {docs} {SENTENCES[names[group[0]]]}")

def summarise(groups, texts: list[str]) -> list[str]:
    from ch13_2_wiring_the_rag_pipeline import FlanGenerator

    generate = FlanGenerator()
    return [generate("Summarize: " + " ".join(texts[i] for i in group))
            for group in groups]


if __name__ == "__main__":
    summaries = summarise(groups, texts)
    for group, summary in zip(groups, summaries):
        print(f"{len(group):2} -> {summary}")

if __name__ == "__main__":
    nodes = {n: labelled(n) for n in names}
    for i, summary in enumerate(summaries):
        nodes[f"level1/{i}"] = summary
    top = cluster(summaries, 2)
    for i, summary in enumerate(summarise(top, summaries)):
        nodes[f"level2/{i}"] = summary
    search = Hybrid(nodes)
    print(len(nodes), "nodes")
    print(sum(search(q, 1)[0] == needed for q, needed in NEEDLES), "of 6")
