from ch18_alder import CHUNKS, QUESTIONS, recall_at, searchers

raw = searchers(CHUNKS)

if __name__ == "__main__":
    for name, search in raw.items():
        print(f"{name:7}first {recall_at(search, 1):2}/12   "
              f"top three {recall_at(search, 3):2}/12")

if __name__ == "__main__":
    question = QUESTIONS[4][0]
    print(question)
    for name in raw["hybrid"](question)[:3]:
        print(" ", CHUNKS[name])
