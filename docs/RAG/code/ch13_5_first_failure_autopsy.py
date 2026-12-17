from ch3_3_inverted_index import build_index
from ch3_5_bm25 import bm25
from ch3_7_ranked_retrieval_and_top_k import top_k
from ch13_2_wiring_the_rag_pipeline import FlanGenerator, MiniLMEncoder, Pipeline, render


if __name__ == "__main__":
    question = "How do I clear error E-4022 in the label printer?"
    wanted = "printer/r1/2"
    generator = FlanGenerator()
    pipeline = Pipeline(MiniLMEncoder())
    print("Indexed target:", pipeline.chunks[wanted])

    baseline = pipeline.run(question, generator)
    print("Baseline prompt:\n" + baseline.prompt)
    print("Baseline answer:", baseline.answer)
    assert wanted not in baseline.packed

    wide = pipeline.run(question, generator, k=3)
    print("Wider candidates:", [(name, round(score, 3)) for name, score in wide.retrieved])
    assert wanted in {name for name, _ in wide.retrieved}

    tight = pipeline.run(question, generator, k=3, max_chars=len(render(question, [])))
    assert tight.retrieved == wide.retrieved and not tight.packed
    print("Packed with question-only budget:", tight.packed)

    postings, lengths = build_index(pipeline.chunks)
    name, _ = top_k(bm25(postings, lengths, question), 1)[0]
    assert name == wanted
    repaired = generator(render(question, [(name, pipeline.chunks[name])]))
    print("Lexical top hit:", name)
    print("Answer with that passage:", repaired)
    revised = "What action does the procedure say to take for E-4022?"
    print("Answer with task-focused wording:",
          generator(render(revised, [(name, pipeline.chunks[name])])))
