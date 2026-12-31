from ch18_2_contextual_embeddings import with_context
from ch18_alder import CHUNKS, QUESTIONS, recall_at, searchers

plain, context = searchers(CHUNKS), searchers(with_context())

if __name__ == "__main__":
    print(f"{'':8}{'plain':>8}{'context':>9}   (first place, of 12)")
    for name in ("dense", "bm25", "hybrid"):
        print(f"{name:8}{recall_at(plain[name], 1):8}"
              f"{recall_at(context[name], 1):9}")

if __name__ == "__main__":
    for question, needed in QUESTIONS:
        if context["hybrid"](question)[0] != needed:
            print(question)
            for name in ("dense", "bm25"):
                print(f"   {name:6}{context[name](question)[:2]}")
