from ch19_alder import (NEEDLES, QUESTIONS, SECTIONS, SENTENCES, Hybrid,
                        labelled)


def outline(document: str) -> None:
    seen = []
    for path, ids in SECTIONS.items():
        if not ids[0].startswith(document + "/"):
            continue
        parts = path.split(" > ")
        for depth, title in enumerate(parts):
            if parts[:depth + 1] not in seen:
                seen.append(parts[:depth + 1])
                print("  " * depth + title)


if __name__ == "__main__":
    outline("alder")

def subtree(prefix: str) -> list[str]:
    return [name for path, ids in SECTIONS.items()
            if path == prefix or path.startswith(prefix + " > ")
            for name in ids]


flat = Hybrid({name: labelled(name) for name in SENTENCES})

if __name__ == "__main__":
    wanted = subtree("Alder handbook > Returns")
    for question in ("What are all of Alder's rules on returns?",
                     "List every Alder returns rule."):
        top = flat(question, len(wanted))
        print(f"{len(set(top) & set(wanted))} of {len(wanted)}  {question}")
        for name in top:
            if name not in wanted:
                print("   stray:", name, SENTENCES[name])

headings = Hybrid({path: path for path in SECTIONS})
by_text = Hybrid({path: path + ". " + " ".join(SENTENCES[i] for i in ids)
                  for path, ids in SECTIONS.items()})

if __name__ == "__main__":
    for label, search in (("headings only", headings), ("with text", by_text)):
        found = sum(needed in SECTIONS[search(q, 1)[0]]
                    for q, needed in NEEDLES)
        whole = sum(set(needed) <= set(SECTIONS[search(q, 1)[0]])
                    for q, needed in QUESTIONS)
        print(f"{label:14}single facts {found}/6   questions {whole}/6")
