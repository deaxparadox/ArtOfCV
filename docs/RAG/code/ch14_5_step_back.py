from ch14_alder import Search

QUESTION = ("I sent a Depot B order at 17:20 on a weekday, "
            "when does it go out?")

search = Search()


def top(query: str) -> list[str]:
    return [name for name, _ in search(query, k=3)]


print("original:", top(QUESTION))

STEP_BACK = "What happens to orders that miss the cutoff?"
print("step back:", top(STEP_BACK))

def one_of_each(specific: str, general: str) -> list[str]:
    chosen: list[str] = []
    for query in (specific, general):
        for name in top(query):
            if name not in chosen:
                chosen.append(name)
                break
    return chosen


print("together:", one_of_each(QUESTION, STEP_BACK))
