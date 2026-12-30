from ch13_2_wiring_the_rag_pipeline import FlanGenerator

llm = FlanGenerator()
WEEKDAY = "Depot A accepts same-day orders until 15:30 on weekdays."
HOLIDAY = "On published holidays Depot A closes its order desk at 13:00."
QUESTION = "When does the Depot A order desk close on published holidays?"


def ask(passages: list[str]) -> str:
    return llm("Answer from the context.\n"
               f"Context: {' '.join(passages)}\nQuestion: {QUESTION}\nAnswer:")


if __name__ == "__main__":
    print("holiday last: ", ask([WEEKDAY, HOLIDAY]))
    print("holiday first:", ask([HOLIDAY, WEEKDAY]))
    other = "When does the Depot A order desk close on weekdays?"
    for label, order in (("weekday first", [WEEKDAY, HOLIDAY]),
                         ("weekday last ", [HOLIDAY, WEEKDAY])):
        context = " ".join(order)
        print(label, llm(f"Answer from the context.\nContext: {context}\n"
                         f"Question: {other}\nAnswer:"))

def best_last(ranked: list) -> list:
    return ranked[::-1]


def edges(ranked: list) -> list:
    front, back = ranked[0::2], ranked[1::2]
    return front + back[::-1]


if __name__ == "__main__":
    ranked = ["r1", "r2", "r3", "r4", "r5"]
    print("best last:", best_last(ranked))
    print("edges:    ", edges(ranked))
