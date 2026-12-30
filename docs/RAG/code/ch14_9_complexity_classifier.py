from ch14_alder import Search

LEVELS = ["none", "single", "multi"]
EXAMPLES = {
    "none": ["thanks, that's all", "hello there", "ok great",
             "see you tomorrow"],
    "single": ["what is the Depot A cutoff", "how do I return an item",
               "the printer paper is stuck",
               "when does the carrier collect"],
    "multi": ["can an order from Bay 7 leave on a holiday",
              "my parcel is damaged and how do I return it",
              "which cutoff applies to the depot serving Bay 3",
              "compare both depots' holiday rules"],
}

encoder = Search().encoder
example_vectors = {
    level: encoder.encode(texts) for level, texts in EXAMPLES.items()
}

def scores(message: str) -> list[tuple[float, str]]:
    vector = encoder.encode([message])[0]
    best = (
        (float((rows @ vector).max()), level)
        for level, rows in example_vectors.items()
    )
    return sorted(best, reverse=True)


for score, level in scores("does the depot for Bay 7 work on holidays"):
    print(f"{score:.3f}  {level}")

TESTS = [
    ("cheers, bye", "none"), ("good morning", "none"),
    ("great, thank you so much", "none"), ("sounds good", "none"),
    ("when do Depot B weekday orders close", "single"),
    ("error E-4021 on the label printer", "single"),
    ("what happens to late orders", "single"),
    ("my box got squashed", "single"),
    ("and on holidays?", "single"),
    ("does the depot for Bay 7 work on holidays", "multi"),
    ("what is the cutoff at both depots", "multi"),
    ("the box arrived broken, can I send it back "
     "and how long do I have", "multi"),
    ("for Bay 3, when must I order by", "multi"),
]

def classify(message: str, margin: float) -> str:
    (first_score, first), (second_score, second), _ = scores(message)
    if first_score - second_score < margin:
        return max(first, second, key=LEVELS.index)
    return first


def evaluate(margin: float) -> None:
    correct = under = over = 0
    for message, truth in TESTS:
        gap = LEVELS.index(classify(message, margin)) - LEVELS.index(truth)
        correct += gap == 0
        under += gap < 0
        over += gap > 0
    print(f"margin {margin:.2f}: right {correct:2}, "
          f"under {under}, over {over}")

for margin in (0.0, 0.1, 0.2, 0.3):
    evaluate(margin)

for message, truth in TESTS:
    predicted = classify(message, 0.0)
    if LEVELS.index(predicted) > LEVELS.index(truth):
        print(f"{scores(message)[0][0]:.3f}  {message}")

for score, level in scores("what is the cutoff at both depots"):
    print(f"{score:.3f}  {level}")
