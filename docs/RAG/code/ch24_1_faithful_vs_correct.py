from ch24_alder import SOURCES, Entailment, label

entail = Entailment()
OLD = "Alder accepts weekday orders until 17:00 for same-day dispatch."
current = {"weekday cutoff": "15:30", "refund days": "10"}

CUTOFF = "The weekday cutoff is {} for same-day dispatch."
REFUND = "Refunds are paid within {} days."
CASES = [  # context, fact, value claimed, sentence
    (SOURCES["S1"], "weekday cutoff", "15:30", CUTOFF),
    (OLD, "weekday cutoff", "17:00", CUTOFF),
    (SOURCES["S1"], "refund days", "10", REFUND),
    (SOURCES["S1"], "refund days", "60", REFUND),
]

if __name__ == "__main__":
    for context, fact, value, sentence in CASES:
        claim = sentence.format(value)
        print(f"model says {label(entail(context, claim)):13} "
              f"true today={current[fact] == value!s:5} {claim}")
