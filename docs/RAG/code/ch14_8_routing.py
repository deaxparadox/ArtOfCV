import re

from ch14_alder import CHUNKS, Search

search = Search()

for message in ["thanks, that's all!", "where is my van right now",
                "how do I return something"]:
    name, score = search(message, k=1)[0]
    print(f"{score:.3f}  {name:8} {message}")

SMALLTALK = re.compile(
    r"(thanks|thank you|hello|hi|cheers|bye)(,? that's all)?[.!]*"
)
RULES = {
    "printer": r"\be-?\d{4}\b|\bprinter\b|\blabel\b",
    "tracking": r"\bwhere is\b|\bright now\b|\brunning late\b",
    "handbook": r"\b(order|depot|bay|cutoff|holiday|return|parcel)s?\b",
}


def route(message: str) -> set[str]:
    text = message.casefold().strip()
    if SMALLTALK.fullmatch(text):
        return {"none"}
    chosen = {
        name for name, pattern in RULES.items() if re.search(pattern, text)
    }
    return chosen or {"handbook", "printer"}

for message in [
    "thanks, that's all!",
    "where is my van right now",
    "my label printer shows E-4022",
    "thanks, where is my van",
    "printer is stuck, will my order make the cutoff?",
    "my box got squashed",
]:
    print(sorted(route(message)), message)

def passages_for(routes: set[str]) -> set[str]:
    allowed: set[str] = set()
    if "printer" in routes:
        allowed |= {name for name in CHUNKS if name.startswith("E-")}
    if "handbook" in routes:
        allowed |= {name for name in CHUNKS if not name.startswith("E-")}
    return allowed


for message in ["thanks, that's all!", "where is my van right now"]:
    routes = route(message)
    print(sorted(routes), len(passages_for(routes)), "passages")
