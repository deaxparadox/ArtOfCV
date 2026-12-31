import re

from ch21_3_building import TRIPLES
from ch21_4_graph_structures import adjacency

near = adjacency(TRIPLES)
edges = sum(len(v) for v in near.values()) / 2


def modularity(groups: list[set]) -> float:
    total = 0.0
    for group in groups:
        inside = sum(len(near[node] & group) for node in group) / 2
        degrees = sum(len(near[node]) for node in group)
        total += inside / edges - (degrees / (2 * edges)) ** 2
    return total


if __name__ == "__main__":
    print(f"all together {modularity([set(near)]):.3f}")
    print(f"all alone    {modularity([{n} for n in near]):.3f}")


def communities() -> list[set]:
    groups = [{node} for node in sorted(near)]
    while len(groups) > 1:
        score, i, j = max(
            (modularity([g for k, g in enumerate(groups) if k not in (i, j)]
                        + [groups[i] | groups[j]]), i, j)
            for i in range(len(groups)) for j in range(i + 1, len(groups)))
        if score <= modularity(groups) + 1e-12:
            break
        groups[i] |= groups.pop(j)
    return groups


if __name__ == "__main__":
    found = communities()
    print(f"Q = {modularity(found):.3f}")
    for number, group in enumerate(found):
        print(number, sorted(group))


def facts(group: set) -> list[str]:
    return [f"{h} {r.replace('_', ' ')} {t}."
            for h, r, t, _ in TRIPLES if h in group]


if __name__ == "__main__":
    from ch13_2_wiring_the_rag_pipeline import FlanGenerator

    group = next(g for g in found if "a sorter failure" in g)
    print(*facts(group), sep="\n")
    print("summary:", FlanGenerator()("Summarize: " + " ".join(facts(group))))


from collections import Counter

def map_causes(report: str) -> Counter:
    return Counter(re.findall(r"delayed by ([^.]+)\.", report))


if __name__ == "__main__":
    reports = [" ".join(facts(group)) for group in found]
    total = Counter()
    for number, report in enumerate(reports):
        partial = map_causes(report)
        if partial:
            print(number, dict(partial))
        total += partial
    print("reduced:", total.most_common())
