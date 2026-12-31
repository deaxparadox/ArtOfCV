from ch21_6_retrieval_over_graphs import SOFTWARE, follow
from ch21_alder import NOTES, QUESTION

PATH = follow("Order 1003", SOFTWARE)


def as_triples(path) -> str:
    return "\n".join(f"[{n}] ({h}, {r}, {t})" for h, r, t, n in path)


def as_path(path) -> str:
    text = path[0][0]
    for _, relation, tail, note in path:
        text += f" -{relation} [{note}]-> {tail}"
    return text


def as_notes(path) -> str:
    return "\n".join(f"[{n}] {NOTES[n]}" for *_, n in path)


def as_adjacency(path) -> str:
    return "\n".join(f"{h}: {r} {t} [{n}]" for h, r, t, n in path)


FORMS = {"triples": as_triples, "path": as_path,
         "notes": as_notes, "adjacency": as_adjacency}

if __name__ == "__main__":
    for label, form in FORMS.items():
        text = form(PATH)
        print(f"--- {label}: {len(text.split())} words")
        print(text)


from ch21_6_retrieval_over_graphs import graph, link, subgraph


def as_node(name: str) -> str:
    facts = [f"{r} {t} [{n}]" for h, r, t, n in graph[name] if h == name]
    return f"{name}: " + "; ".join(facts)



if __name__ == "__main__":
    print(as_node("Depot B"))
    print()
    edges = subgraph(link("order 1003, order 1004 and Tomas Berg"))
    for head in dict.fromkeys(t[0] for t in edges):
        kept = [f"{r} {t} [{n}]" for h, r, t, n in edges if h == head]
        print(f"{head}: " + "; ".join(kept))


def prompt(evidence: str) -> str:
    return (f"Answer using the facts.\n{evidence}\n"
            f"Question: {QUESTION}\nAnswer:")


if __name__ == "__main__":
    from ch13_2_wiring_the_rag_pipeline import FlanGenerator

    generate = FlanGenerator()
    for label, form in FORMS.items():
        print(f"{label:10} {generate(prompt(form(PATH)))!r}")


if __name__ == "__main__":
    for label in ("triples", "notes", "adjacency"):
        print(f"{label:10} {generate(prompt(FORMS[label](PATH[::-1])))!r}")


if __name__ == "__main__":
    broken = [t for t in PATH if t[3] != "n02"]
    print(repr(generate(prompt(as_triples(broken)))))


from ch21_2_workflow import neighbourhood

if __name__ == "__main__":
    wide = neighbourhood(graph, "Order 1003", 4)
    print("path:", len(PATH), "edges; neighbourhood:", len(wide), "edges")
