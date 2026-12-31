from ch21_3_building import build
from ch21_4_graph_structures import adjacency
from ch21_5_communities import communities
from ch21_alder import NOTES

if __name__ == "__main__":
    groups = communities()
    print(f"flat index : {len(NOTES)} embeddings, 0 model calls")
    print(f"graph index: {len(NOTES)} extraction calls, "
          f"{len(groups)} report calls")


NEW = {"n21": "Swiftway uses Sorter S2."}


def reports(notes: dict[str, str]) -> set[frozenset]:
    import ch21_5_communities as c

    triples = build(notes)
    c.near = adjacency(triples)
    c.edges = sum(len(v) for v in c.near.values()) / 2
    return {
        frozenset((h, r, t) for h, r, t, _ in triples if h in group)
        for group in c.communities()}


if __name__ == "__main__":
    before, after = reports(NOTES), reports({**NOTES, **NEW})
    print("reports before:", len(before), " after:", len(after))
    print("unchanged:", len(before & after))
    print("to write again:", len(after - before))


def support(triples) -> dict[tuple, set]:
    table = {}
    for head, relation, tail, note in triples:
        table.setdefault((head, relation, tail), set()).add(note)
    return table


def delete(table: dict, note: str) -> list[tuple]:
    gone = []
    for edge, notes in list(table.items()):
        notes.discard(note)
        if not notes:
            del table[edge]
            gone.append(edge)
    return gone


if __name__ == "__main__":
    table = support(build({**NOTES, "n22": "Depot B uses Sorter S2."}))
    print("delete n03:", delete(table, "n03"))
    print("delete n22:", delete(table, "n22"))
