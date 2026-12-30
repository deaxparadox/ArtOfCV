import re

from ch13_2_wiring_the_rag_pipeline import FlanGenerator
from ch14_alder import Search

PREVIOUS = "What time do Depot A weekday orders close?"


def show(search: Search, query: str) -> None:
    hits = search(query, k=2)
    print(query)
    print("  ", [(name, round(score, 3)) for name, score in hits])


search = Search()
show(search, f"{PREVIOUS} and on holidays?")

show(search, f"{PREVIOUS} my printer paper is stuck")

HISTORY = f"User: {PREVIOUS}\nAssistant: 15:30."


def rewrite_prompt(history: str, message: str) -> str:
    return (
        "Rewrite the last question so it can be understood "
        "without the conversation.\n"
        f"{history}\nUser: {message}\nStandalone question:"
    )

flan = FlanGenerator()
FOLLOW_UPS = ["and on holidays?", "what about Depot B?"]
flan_output = {
    message: flan(rewrite_prompt(HISTORY, message))
    for message in FOLLOW_UPS
}
for message, rewritten in flan_output.items():
    print(f"{message} -> {rewritten}")

SCRIPTED = {
    "and on holidays?":
        "What time do Depot A published holiday orders close?",
    "what about Depot B?":
        "What is the Depot B weekday order cutoff?",
    "my printer paper is stuck":
        "my printer paper is stuck",
}
for message, rewritten in SCRIPTED.items():
    show(search, rewritten)

ENTITY = re.compile(r"\b(?:depot [a-z]|bay \d+|e-?\d{4})\b")


def entities(text: str) -> set[str]:
    found = ENTITY.findall(text.casefold())
    return {name.replace("-", "") for name in found}

def accept(history: str, message: str, rewritten: str) -> str:
    asked = entities(message)
    allowed = asked | entities(history)
    used = entities(rewritten)
    if "?" in message and not rewritten.endswith("?"):
        return message
    if not asked <= used or not used <= allowed:
        return message
    return rewritten

for message, rewritten in flan_output.items():
    print(f"{message!r} kept as {accept(HISTORY, message, rewritten)!r}")

guess = "What time do Depot C holiday orders close?"
print(accept(HISTORY, "and on holidays?", guess))
good = SCRIPTED["and on holidays?"]
print(accept(HISTORY, "and on holidays?", good))

def pin_error_code(message: str, hits: list[str]) -> list[str]:
    match = re.search(r"\be-?(\d{4})\b", message.casefold())
    if not match:
        return hits
    code = f"E-{match[1]}"
    if code not in search.index:
        return hits
    return [code] + [name for name in hits if name != code]


message = "my label thing is showing E4022"
hits = [name for name, _ in search(message, k=3)]
print("similarity only:", hits)
print("code pinned:    ", pin_error_code(message, hits))
