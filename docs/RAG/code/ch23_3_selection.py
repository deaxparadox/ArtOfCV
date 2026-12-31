from ch19_alder import (NEEDLES, PATHS, QUESTIONS, SECTIONS, SENTENCES,
                        Hybrid, labelled, words)

search = Hybrid({n: labelled(n) for n in SENTENCES})
TESTS = QUESTIONS + [(q, [n]) for q, n in NEEDLES]


def sentence(name: str) -> list[str]:
    return [name]


def section(name: str) -> list[str]:
    return SECTIONS[" > ".join(PATHS[name])]


def pack(question: str, unit, budget: int) -> list[str]:
    chosen: list[str] = []
    for name in search(question, len(SENTENCES)):
        new = [n for n in unit(name) if n not in chosen]
        if new and words(chosen + new) <= budget:
            chosen += new
    return chosen


def covered(select) -> tuple[int, float]:
    got = [(select(q), need) for q, need in TESTS]
    return (sum(set(need) <= set(chosen) for chosen, need in got),
            sum(words(chosen) for chosen, _ in got) / len(got))


if __name__ == "__main__":
    for budget in (25, 50, 100):
        for unit in (sentence, section):
            hits, size = covered(lambda q: pack(q, unit, budget))
            print(f"{budget:4} words  {unit.__name__:9}"
                  f"{hits:3}/{len(TESTS)} covered  {size:5.1f} used")
