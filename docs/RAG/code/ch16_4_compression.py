import re

from ch13_2_wiring_the_rag_pipeline import FlanGenerator
from ch16_alder import CHUNKS, CrossEncoder

NOTICE = (
    "Depot A accepts same-day orders until 15:30 on weekdays. "
    "Orders received later ship on the next working day. "
    "The canteen on the second floor serves soup on Fridays. "
    "Visitors must wear a yellow vest. "
    "On published holidays Depot A closes its order desk at 13:00. "
    "The car park is resurfaced every spring."
)
score_pairs = CrossEncoder()


def compress(question: str, text: str, threshold: float) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    scores = score_pairs(question, sentences)
    return " ".join(s for s, score in zip(sentences, scores)
                    if score > threshold)

llm = FlanGenerator()


def ask(context: str, question: str) -> str:
    return llm(f"Answer from the context.\nContext: {context}\n"
               f"Question: {question}\nAnswer:")


if __name__ == "__main__":
    question = "When does the Depot A order desk close on published holidays?"
    short = compress(question, NOTICE, 0.0)
    print(short)
    print("full notice:", ask(NOTICE, question))
    print("compressed: ", ask(short, question))
    sentences = re.split(r"(?<=[.!?])\s+", NOTICE)
    moved = " ".join(sorted(sentences, key=lambda s: "holidays" not in s))
    print("all six, holiday first:", ask(moved, question))

if __name__ == "__main__":
    question = "When do late orders ship?"
    for threshold in (0.0, -5.0):
        print(threshold, "->", compress(question, NOTICE, threshold))

if __name__ == "__main__":
    for question, name in (("can I send it to a different house", "address"),
                           ("what's the weather", "carrier")):
        score = score_pairs(question, [CHUNKS[name]])[0]
        print(f"{score:6.1f}  {name:8}{question}")

if __name__ == "__main__":
    question = "When does the Depot A order desk close on published holidays?"
    print(llm("Summarize only what is relevant to the question.\n"
              f"Question: {question}\nText: {NOTICE}\nSummary:"))
