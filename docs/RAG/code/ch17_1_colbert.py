from ch17_alder import CHUNKS, QUESTIONS, ColBERT, maxsim

model = ColBERT()
INDEX = {name: model.passage(text) for name, text in CHUNKS.items()}


def search(question: str) -> list[str]:
    _, query = model.query(question)
    return sorted(INDEX, key=lambda n: -maxsim(query, INDEX[n][1]))

if __name__ == "__main__":
    question = "my box got squashed"
    tokens, query = model.query(question)
    passage_tokens, passage = INDEX["damaged"]
    similarity = query @ passage.T
    real = tokens.index("[MASK]")
    for i in range(real):
        best = int(similarity[i].argmax())
        print(f"{tokens[i]:8}-> {passage_tokens[best]:8}"
              f"{similarity[i, best]:.2f}")
    total = similarity.max(axis=1)
    print(f"words and markers {total[:real].sum():.1f}, "
          f"[MASK] slots {total[real:].sum():.1f}")

if __name__ == "__main__":
    for name in ("damaged", "PX-100-B"):
        total = (query @ INDEX[name][1].T).max(axis=1)
        print(f"{name:9}words and markers {total[:real].sum():.2f}  "
              f"[MASK] {total[real:].sum():.2f}  score {total.sum():.2f}")

if __name__ == "__main__":
    first = top3 = 0
    for question, needed, _, _ in QUESTIONS:
        ranked = search(question)
        first += ranked[0] == needed
        top3 += needed in ranked[:3]
        if ranked[0] != needed:
            print(f"{question!r}: needed {needed} at "
                  f"{ranked.index(needed) + 1}")
    print(f"first {first}/18, top three {top3}/18")
