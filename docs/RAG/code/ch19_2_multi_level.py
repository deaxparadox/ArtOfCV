from ch19_alder import (NEEDLES, SECTIONS, SENTENCES, SUMMARIES, Hybrid,
                        labelled)

documents = Hybrid({d: SUMMARIES[d] for d in ("alder", "birch")})


def top_down(question: str, beam: int) -> tuple[list[str], str]:
    chosen = documents(question, beam)
    inside = {path: SUMMARIES[path] for path, ids in SECTIONS.items()
              if ids[0].split("/")[0] in chosen}
    sections = Hybrid(inside)(question, beam)
    leaves = {i: labelled(i) for path in sections for i in SECTIONS[path]}
    return sections, Hybrid(leaves)(question, 1)[0]

if __name__ == "__main__":
    question, needed = NEEDLES[1]
    sections, answer = top_down(question, 1)
    print(question)
    print(" went to", sections)
    print(" answer ", SENTENCES[answer])
    print(" needed ", SENTENCES[needed])

def hits(beam: int) -> int:
    return sum(top_down(q, beam)[1] == needed for q, needed in NEEDLES)


flat = Hybrid({i: labelled(i) for i in SENTENCES})

if __name__ == "__main__":
    for beam in (1, 2, 3):
        print(f"top-down, beam {beam}: {hits(beam)}/6")
    found = sum(flat(q, 1)[0] == needed for q, needed in NEEDLES)
    print(f"flat sentences:   {found}/6")

together = Hybrid({**{i: labelled(i) for i in SENTENCES},
                   **{path: SUMMARIES[path] for path in SECTIONS}})

if __name__ == "__main__":
    covered = 0
    for question, needed in NEEDLES:
        top = together(question, 1)[0]
        covered += needed == top or needed in SECTIONS.get(top, [])
    print(f"all levels in one index: {covered}/6")
