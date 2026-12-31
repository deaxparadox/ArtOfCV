from ch21_3_building import TRIPLES


def adjacency(triples) -> dict[str, set]:
    near = {}
    for head, _, tail, _ in triples:
        near.setdefault(head, set()).add(tail)
        near.setdefault(tail, set()).add(head)
    return near


if __name__ == "__main__":
    near = adjacency(TRIPLES)
    print(len(near), "nodes")
    for node in ("Order 1003", "a sorter failure"):
        print(node, "->", sorted(near[node]))


def document_graph(triples) -> dict[str, set]:
    mentions = {}
    for head, _, tail, note in triples:
        mentions.setdefault(head, set()).add(note)
        mentions.setdefault(tail, set()).add(note)
    near = {}
    for notes in mentions.values():
        for note in notes:
            near.setdefault(note, set()).update(notes - {note})
    return near


if __name__ == "__main__":
    docs = document_graph(TRIPLES)
    print("n01 ->", sorted(docs["n01"]))
    print("n02 ->", sorted(docs["n02"]))
