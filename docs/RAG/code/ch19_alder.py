"""Shared Chapter 19 corpus: two handbooks whose rules span several sentences."""
import re

from ch15_alder import Retrievers, content

HANDBOOKS = {
    "alder": """# Alder handbook
## Dispatch
### Weekdays
Orders placed before 15:30 leave the same day.
Later orders leave on the next working day.
This cutoff does not apply to refrigerated goods.
Refrigerated goods must be ordered before 12:00.
### Holidays
On published holidays the order desk closes at 13:00.
Nothing is shipped on those days.
Orders wait for the next working day.
## Returns
### Standard goods
Goods can be sent back within 30 days of delivery.
The box must be unopened.
Refunds are paid within 10 days of receipt.
### Medical supplies
Medical supplies cannot be returned once delivered.
The only exception is a faulty item.
Faulty items are collected by our own driver.
## Claims
### Damage
Report damaged goods within 48 hours.
Send two photographs of the outer box.
Keep all packing until the claim is closed.
""",
    "birch": """# Birch handbook
## Dispatch
### Weekdays
Orders placed before 17:00 leave the same day.
Later orders leave the following morning.
This cutoff does not apply to hazardous goods.
Hazardous goods must be ordered one day ahead.
### Holidays
On published holidays the order desk stays closed.
Online orders are still accepted.
They leave on the next working day.
## Returns
### Standard goods
Goods can be sent back within 21 days of delivery.
A return label is required.
Refunds are paid within 14 days of receipt.
### Medical supplies
Medical supplies may be returned within 7 days.
The seal must be intact.
A pharmacist checks every returned item.
## Claims
### Damage
Report damaged goods within 72 hours.
Send one photograph of the damage.
Do not send the goods back until asked.
""",
}


def parse(text: str) -> list[tuple[tuple[str, ...], str]]:
    """Every sentence with the path of headings above it."""
    path: list[str] = []
    rows = []
    for line in text.splitlines():
        heading = re.match(r"(#+) (.*)", line)
        if heading:
            del path[len(heading[1]) - 1:]
            path.append(heading[2])
        elif line.strip():
            rows.append((tuple(path), line.strip()))
    return rows


SENTENCES: dict[str, str] = {}              # id -> sentence
PATHS: dict[str, tuple[str, ...]] = {}      # id -> heading path
for doc, text in HANDBOOKS.items():
    for number, (path, sentence) in enumerate(parse(text)):
        SENTENCES[f"{doc}/{number:02}"] = sentence
        PATHS[f"{doc}/{number:02}"] = path

SECTIONS: dict[str, list[str]] = {}         # "A > B > C" -> sentence ids
for name, path in PATHS.items():
    SECTIONS.setdefault(" > ".join(path), []).append(name)


def labelled(name: str) -> str:
    """A sentence as indexed: its heading path in front."""
    return f"{' > '.join(PATHS[name])}. {SENTENCES[name]}"


# question -> the sentences an answer needs
QUESTIONS = [
    ("What is Alder's weekday cutoff for refrigerated goods?",
     ["alder/02", "alder/03"]),
    ("Can Alder customers return medical supplies?",
     ["alder/10", "alder/11"]),
    ("When do Birch hazardous goods need to be ordered?",
     ["birch/02", "birch/03"]),
    ("What must an Alder customer do about damaged goods?",
     ["alder/13", "alder/14", "alder/15"]),
    ("Explain Birch's rules for orders on holidays.",
     ["birch/04", "birch/05", "birch/06"]),
    ("How long does Alder take to refund standard goods?", ["alder/09"]),
]


class Hybrid:
    """Stop-word-free BM25 and MiniLM over any {name: text}, fused."""

    def __init__(self, texts: dict[str, str]) -> None:
        self.texts = texts
        self.dense = Retrievers(texts)
        self.words = Retrievers({n: content(t) for n, t in texts.items()})

    def __call__(self, question: str, k: int) -> list[str]:
        from ch15_4_rank_and_score_fusion import rrf

        sparse = self.words.sparse(content(question), len(self.texts))
        dense = self.dense.dense(question, len(self.texts))
        return [name for name, _ in rrf(sparse, dense)][:k]


def words(ids: list[str]) -> int:
    return sum(len(SENTENCES[i].split()) for i in ids)


# one-fact questions whose words appear only deep inside a section
NEEDLES = [
    ("What must be ordered before 12:00?", "alder/03"),
    ("Who collects faulty items?", "alder/12"),
    ("Which goods need ordering one day ahead?", "birch/03"),
    ("Who checks returned medical supplies?", "birch/12"),
    ("How many photographs does Alder ask for?", "alder/14"),
    ("Should the box be unopened?", "alder/08"),
]

SUMMARIES = {   # written by hand, one line per section and per handbook
    "alder": "Alder Logistics: dispatch times, returns and damage claims.",
    "birch": "Birch Freight: dispatch times, returns and damage claims.",
    "Alder handbook > Dispatch > Weekdays": "Alder weekday order cutoff.",
    "Alder handbook > Dispatch > Holidays": "Alder holiday order desk.",
    "Alder handbook > Returns > Standard goods": "Alder returns and refunds.",
    "Alder handbook > Returns > Medical supplies": "Alder medical returns.",
    "Alder handbook > Claims > Damage": "Alder damage reports.",
    "Birch handbook > Dispatch > Weekdays": "Birch weekday order cutoff.",
    "Birch handbook > Dispatch > Holidays": "Birch holiday order desk.",
    "Birch handbook > Returns > Standard goods": "Birch returns and refunds.",
    "Birch handbook > Returns > Medical supplies": "Birch medical returns.",
    "Birch handbook > Claims > Damage": "Birch damage reports.",
}
