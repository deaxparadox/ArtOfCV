from ch24_alder import SOURCES, Entailment

ANSWER = [  # statement, cited labels
    ("Weekday orders must be in by 15:30 for same-day dispatch.", ["S1"]),
    ("Returns are accepted for 30 days if the box is unopened.",
     ["S4", "S5"]),
    ("Refunds are paid within 10 days of receipt.", ["S6", "S3"]),
    ("The order desk closes at 13:00 on published holidays.", ["S1"]),
    ("Refrigerated goods must be ordered before 12:00.", []),
]


def score(answer, supports) -> tuple[float, float]:
    recalled, good, total = 0, 0, 0
    for statement, labels in answer:
        full = bool(labels) and supports(labels, statement)
        recalled += full
        for label in labels:
            total += 1
            rest = [x for x in labels if x != label]
            needed = not rest or not supports(rest, statement)
            good += full and (supports([label], statement) or needed)
    return recalled / len(answer), good / max(total, 1)


HUMAN = {0: [{"S1"}], 1: [{"S4", "S5"}], 2: [{"S6"}], 3: [{"S3"}],
         4: [{"S2"}]}
INDEX = {statement: i for i, (statement, _) in enumerate(ANSWER)}


def human(labels, statement) -> bool:
    return any(need <= set(labels) for need in HUMAN[INDEX[statement]])


if __name__ == "__main__":
    recall, precision = score(ANSWER, human)
    print(f"human  recall {recall:.2f}  precision {precision:.2f}")


entail = Entailment()


def model(labels, statement) -> bool:
    premise = " ".join(SOURCES[x] for x in labels)
    return entail(premise, statement)["entailment"] >= 0.5


if __name__ == "__main__":
    recall, precision = score(ANSWER, model)
    print(f"model  recall {recall:.2f}  precision {precision:.2f}")
    for statement, labels in ANSWER:
        if labels and model(labels, statement) != human(labels, statement):
            print("disagrees:", labels, statement)


PADDED = [(statement, list(SOURCES)) for statement, _ in ANSWER]

if __name__ == "__main__":
    for name, judge in (("human", human), ("model", model)):
        recall, precision = score(PADDED, judge)
        print(f"{name}  recall {recall:.2f}  precision {precision:.2f}")
