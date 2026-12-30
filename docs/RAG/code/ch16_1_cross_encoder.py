from ch16_alder import CHUNKS, QUESTIONS, CrossEncoder, FirstStage

first_stage = FirstStage()
score_pairs = CrossEncoder()


def rerank(question: str, names: list[str]) -> list[tuple[str, float]]:
    scores = score_pairs(question, [CHUNKS[n] for n in names])
    return sorted(zip(names, scores), key=lambda pair: -pair[1])

if __name__ == "__main__":
    question = "aisle for PX-100B"
    names = first_stage(question)
    print("first stage:", names[:3])
    for name, score in rerank(question, names)[:3]:
        print(f"{score:6.1f}  {name}")

def position(names: list[str], needed: str) -> int:
    return names.index(needed) + 1 if needed in names else 0


if __name__ == "__main__":
    before = after = 0
    for question, needed, _, _ in QUESTIONS:
        names = first_stage(question)
        reordered = [n for n, _ in rerank(question, names)]
        was, now = position(names, needed), position(reordered, needed)
        before += was == 1
        after += now == 1
        if was != now:
            print(f"{question!r}: {was} -> {now}")
    print(f"first place: {before}/18 -> {after}/18")

if __name__ == "__main__":
    for question in ("which depot does not close at 15:30",
                     "Depot A order at 16:00 on a weekday: ship today?"):
        names = ["A-weekday", "B-weekday", "A-holiday"]
        print(question)
        for name, score in rerank(question, names):
            print(f"{score:6.1f}  {name}")
