import re

from ch21_2_workflow import index, neighbourhood
from ch21_3_building import ALIASES, TRIPLES, canonical
from ch21_4_graph_structures import adjacency

graph, near = index(TRIPLES), adjacency(TRIPLES)


def link(question: str) -> list[str]:
    low, found = question.lower(), []
    names = {*graph, *ALIASES}
    for name in sorted(names, key=lambda n: (-len(n), n)):
        whole = rf"\b{re.escape(name.lower())}\b"
        if re.search(whole, low):
            found.append(canonical(name))
            low = re.sub(whole, "", low)
    return list(dict.fromkeys(found))


if __name__ == "__main__":
    print(link("Is order 1004 handled by NL Freight?"))
    print(link("Why is Mr Berg's depot slow?"))
    print(link("Where is order 10040?"))


if __name__ == "__main__":
    for hops in range(1, 6):
        got = neighbourhood(graph, "Order 1003", hops)
        print(f"{hops} hops: {len(got):2} of {len(TRIPLES)} edges")


def shortest_path(start: str, goal: str) -> list[str] | None:
    queue, seen = [[start]], {start}
    for path in queue:
        if path[-1] == goal:
            return path
        for node in sorted(near[path[-1]] - seen):
            seen.add(node)
            queue.append([*path, node])
    return None


if __name__ == "__main__":
    print(shortest_path(*link("How is order 1003 tied to Tomas Berg?")))
    print(shortest_path("Order 1002", "Order 1003"))


def follow(start: str, relations: list[str]) -> list[tuple]:
    node, path = start, []
    for wanted in relations:
        step = next((t for t in graph.get(node, [])
                     if t[0] == node and t[1] == wanted), None)
        if step is None:
            return path
        path.append(step)
        node = step[2]
    return path


SOFTWARE = ["shipped_by", "operates_from", "uses", "firmware_from"]

if __name__ == "__main__":
    for step in follow("Order 1003", SOFTWARE):
        print(step)


def subgraph(names: list[str]) -> list[tuple]:
    nodes = set()
    for i, start in enumerate(names):
        for goal in names[i + 1:]:
            nodes.update(shortest_path(start, goal) or [])
    return [t for t in TRIPLES if t[0] in nodes and t[2] in nodes]


if __name__ == "__main__":
    ask = "What links order 1003, order 1004 and Tomas Berg?"
    for head, relation, tail, _ in subgraph(link(ask)):
        print(head, relation, tail)


def pagerank(seeds: list[str], damping: float = 0.5) -> list[tuple]:
    home = {v: (v in seeds) / len(seeds) for v in near}
    score = dict(home)
    for _ in range(50):
        score = {v: (1 - damping) * home[v] + damping *
                 sum(score[u] / len(near[u]) for u in near[v])
                 for v in near}
    return sorted(score.items(), key=lambda p: (-p[1], p[0]))


if __name__ == "__main__":
    for node, value in pagerank(["Order 1003"])[:7]:
        print(f"{value:.3f}  {node}")


from ch15_alder import Retrievers
from ch21_alder import QUESTION

if __name__ == "__main__":
    lines = {f"t{i:02}": f"{h} {r.replace('_', ' ')} {t}"
             for i, (h, r, t, _) in enumerate(TRIPLES)}
    for name, score in Retrievers(lines).dense(QUESTION, 4):
        print(f"{score:.2f}  {lines[name]}")
