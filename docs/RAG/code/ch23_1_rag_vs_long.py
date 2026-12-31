INPUT, CACHE_READ, OUTPUT = 4.00, 0.20, 20.00  # dollars per million
LIBRARY, RETRIEVED, ANSWER = 200_000, 3_000, 500  # tokens


def cost(input_tokens: int, rate: float = INPUT) -> float:
    return (input_tokens * rate + ANSWER * OUTPUT) / 1_000_000


if __name__ == "__main__":
    for name, each in (("whole library", cost(LIBRARY)),
                       ("whole library, cached", cost(LIBRARY, CACHE_READ)),
                       ("retrieved passages", cost(RETRIEVED))):
        print(f"{name:23}${each:.3f} each  ${each * 10_000:8,.0f} per 10,000")


from ch13_2_wiring_the_rag_pipeline import FlanGenerator
from ch19_alder import SENTENCES, Hybrid, labelled

flan = FlanGenerator()
search = Hybrid({n: labelled(n) for n in SENTENCES})
FULL = " ".join(SENTENCES.values())  # same plain text, all of it


def ask(question: str, context: str) -> str:
    return flan("Answer from the text. If the text does not say, answer "
                f"unanswerable.\nText: {context}\nQuestion: {question}")


def retrieved(question: str) -> str:
    return " ".join(SENTENCES[n] for n in search(question, 3))


if __name__ == "__main__":
    for question in ("Who collects faulty items?",
                     "How long does Alder take to refund standard goods?",
                     "What must be ordered before 12:00?",
                     "How many photographs does Alder ask for?"):
        print(question)
        print("  three sentences:", repr(ask(question, retrieved(question))))
        print("  every sentence: ", repr(ask(question, FULL)[:45]))
