import argparse
from dataclasses import dataclass

from ch13_2_wiring_the_rag_pipeline import FlanGenerator, MiniLMEncoder, Pipeline


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    sources: tuple[str, ...]
    answer_terms: tuple[str, ...]


CASES = [
    Case("A weekday", "What time do Depot A weekday orders close for same-day dispatch?",
         ("handbook/r2/1",), ("15:30",)),
    Case("A holiday", "What time do Depot A published holiday orders close?",
         ("handbook/r2/2",), ("13:00",)),
    Case("B weekday", "What time do Depot B weekday orders close for same-day dispatch?",
         ("handbook/r2/3",), ("17:00",)),
    Case("E-4021", "What should I do when printer error E-4021 appears?",
         ("printer/r1/1",), ("restart", "connection")),
    Case("E-4022", "How do I clear error E-4022 in the label printer?",
         ("printer/r1/2",), ("jam",)),
    Case("Carrier", "When does the carrier collect loaded vans?",
         ("carrier/r1/1",), ("17:00",)),
    Case("Bay routing", "Which depot processes orders from Bay 7?",
         ("routing/r1/1",), ("depot b",)),
    Case("Sunday", "When do Sunday orders close at Depot A?", (), ()),
    Case("Customs", "What is the customs surcharge in euros?", (), ()),
    Case("Bay cutoff", "For a weekday order from Bay 7, when does its depot stop accepting same-day orders?",
         ("routing/r1/1", "handbook/r2/3"), ("17:00",)),
]


def evaluate() -> bool:
    pipeline = Pipeline(MiniLMEncoder())
    generator = FlanGenerator()
    evidence_passes = answer_passes = 0
    for case in CASES:
        result = pipeline.run(case.question, generator)
        normalized = result.answer.strip().casefold()
        if case.sources:
            evidence_ok = set(case.sources).issubset(result.packed)
            answer_ok = all(term in normalized for term in case.answer_terms)
        else:
            evidence_ok = not result.packed
            answer_ok = normalized == "insufficient evidence."
        evidence_passes += evidence_ok
        answer_passes += answer_ok
        print(f"{case.name}: evidence={evidence_ok}, answer={answer_ok}")
    total = len(CASES)
    print(f"Evidence: {evidence_passes}/{total}. Answers: {answer_passes}/{total}.")
    return evidence_passes == answer_passes == total


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--strict", action="store_true")
    options = cli.parse_args()
    passed = evaluate()
    if options.strict and not passed:
        raise SystemExit(1)
