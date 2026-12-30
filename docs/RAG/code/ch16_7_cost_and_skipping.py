import time

from ch16_alder import CHUNKS, QUESTIONS, CrossEncoder, FirstStage, content

first_stage = FirstStage()
score_pairs = CrossEncoder()

if __name__ == "__main__":
    texts = list(CHUNKS.values())
    score_pairs("warm up", texts)
    for count in (5, 10, 18):
        start = time.perf_counter()
        for _ in range(10):
            score_pairs("Depot A holiday cutoff", texts[:count])
        ms = (time.perf_counter() - start) * 100
        print(f"{count:2} pairs: {ms:.0f} ms")

from ch13_2_wiring_the_rag_pipeline import FlanGenerator

if __name__ == "__main__":
    llm = FlanGenerator()
    prompt = (f"Passage: {CHUNKS['A-holiday']}\n"
              "Question: Depot A holiday cutoff\n"
              "Does the passage answer the question? yes or no:")
    llm(prompt)
    start = time.perf_counter()
    for _ in range(5):
        llm(prompt)
    ms = (time.perf_counter() - start) * 200
    print(f"one pointwise judgement: {ms:.0f} ms")

def answer_order(question: str, always: bool) -> tuple[str, int]:
    names = first_stage(question)
    sparse = first_stage.words.sparse(content(question), 1)
    dense = first_stage.full.dense(question, 1)
    agreed = bool(sparse) and sparse[0][0] == dense[0][0]
    if agreed and not always:
        return dense[0][0], 0
    scores = score_pairs(question, [CHUNKS[n] for n in names])
    return names[scores.index(max(scores))], len(names)


if __name__ == "__main__":
    for label, always in (("always rerank", True), ("skip if agreed", False)):
        right = pairs = 0
        for question, needed, _, _ in QUESTIONS:
            best, used = answer_order(question, always)
            right += best == needed
            pairs += used
        print(f"{label:15}first {right}/18, pairs scored {pairs}")
