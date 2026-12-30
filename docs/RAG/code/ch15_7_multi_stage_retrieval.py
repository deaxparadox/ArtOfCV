import re

from ch15_4_rank_and_score_fusion import weighted
from ch15_alder import CHUNKS, QUESTIONS, Retrievers, content

full = Retrievers()
words = Retrievers({n: content(t) for n, t in CHUNKS.items()})


def first_stage(question: str, width: int) -> tuple[list, list]:
    sparse = words.sparse(content(question), width)
    dense = full.dense(question, width)
    return sparse, dense

if __name__ == "__main__":
    for width in (1, 2, 3, 5):
        found = 0
        for question, needed, _, _ in QUESTIONS:
            sparse, dense = first_stage(question, width)
            found += needed in {name for name, _ in [*sparse, *dense]}
        print(f"width {width}: needed passage found for {found}/18")

CODE = re.compile(r"\b[a-z]+-\d+[a-z]?\b", re.IGNORECASE)


def mentions(text: str, code: str) -> bool:
    return code.lower() in (c.lower() for c in CODE.findall(text))


def second_stage(question: str, sparse: list, dense: list, k: int) -> list[str]:
    ordered = [name for name, _ in weighted(sparse, dense, 0.5)]
    codes = CODE.findall(question)
    ordered.sort(key=lambda n: not any(mentions(CHUNKS[n], c) for c in codes))
    return ordered[:k]

if __name__ == "__main__":
    question = "aisle for PX-100B"
    sparse, dense = first_stage(question, 3)
    print("fused only:", [n for n, _ in weighted(sparse, dense, 0.5)][:2])
    print("two stages:", second_stage(question, sparse, dense, 2))

if __name__ == "__main__":
    for width in (2, 3, 5):
        kept = 0
        for question, needed, _, _ in QUESTIONS:
            sparse, dense = first_stage(question, width)
            kept += needed in second_stage(question, sparse, dense, 2)
        print(f"width {width}, keep 2: needed passage kept {kept}/18")
