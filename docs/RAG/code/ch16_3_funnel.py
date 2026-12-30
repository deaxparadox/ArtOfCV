from ch16_alder import CHUNKS, QUESTIONS, CrossEncoder, FirstStage

first_stage = FirstStage()
score_pairs = CrossEncoder()


def funnel(question: str, width: int, k: int) -> tuple[list, list]:
    names = first_stage(question, width)
    scores = score_pairs(question, [CHUNKS[n] for n in names])
    ranked = sorted(zip(names, scores), key=lambda pair: -pair[1])
    return names, [name for name, _ in ranked[:k]]

if __name__ == "__main__":
    for width in (1, 3, 5, 8, 18):
        fetched = first = top3 = pairs = 0
        for question, needed, _, _ in QUESTIONS:
            names, kept = funnel(question, width, 3)
            fetched += needed in names
            first += kept[:1] == [needed]
            top3 += needed in kept
            pairs += len(names)
        print(f"width {width:2}: fetched {fetched}  first {first}  "
              f"top3 {top3}  pairs {pairs / 18:.1f}")

if __name__ == "__main__":
    for k in (1, 2, 3, 5):
        hit = words = 0
        for question, needed, _, _ in QUESTIONS:
            _, kept = funnel(question, 5, k)
            hit += needed in kept
            words += sum(len(CHUNKS[n].split()) for n in kept)
        print(f"k {k}: needed passage in prompt {hit}/18, "
              f"{words / 18:.0f} words per question")
