TRIPLES = [  # head, relation, tail, note it came from
    ("Order 1003", "shipped by", "Nordline", "n01"),
    ("Nordline", "operates from", "Depot B", "n02"),
    ("Depot B", "uses", "Sorter S2", "n03"),
    ("Sorter S2", "runs firmware from", "Kestrel Systems", "n04"),
    ("Depot B", "managed by", "Tomas Berg", "n12"),
    ("Order 1002", "shipped by", "Swiftway", "n06"),
    ("Swiftway", "operates from", "Depot A", "n07"),
]


def index(triples) -> dict[str, list]:
    graph = {}
    for triple in triples:
        graph.setdefault(triple[0], []).append(triple)
        graph.setdefault(triple[2], []).append(triple)
    return graph


if __name__ == "__main__":
    graph = index(TRIPLES)
    for head, relation, tail, note in graph["Depot B"]:
        print(f"{head} | {relation} | {tail}   ({note})")


def neighbourhood(graph, start: str, hops: int) -> list:
    seen, frontier, found = {start}, [start], []
    for _ in range(hops):
        following = []
        for node in frontier:
            for triple in graph[node]:
                if triple not in found:
                    found.append(triple)
                for end in (triple[0], triple[2]):
                    if end not in seen:
                        seen.add(end)
                        following.append(end)
        frontier = following
    return found


if __name__ == "__main__":
    for hops in (1, 2, 4):
        got = neighbourhood(graph, "Order 1003", hops)
        print(hops, "hops:", [t[3] for t in got])


def prompt(question: str, triples) -> str:
    facts = "\n".join(f"[{n}] {h} {r} {t}" for h, r, t, n in triples)
    return (f"Facts:\n{facts}\nQuestion: {question}\n"
            "Answer from the facts and cite their labels.")


if __name__ == "__main__":
    ask = "Whose software could be behind the delay of order 1003?"
    print(prompt(ask, neighbourhood(graph, "Order 1003", 4)))
