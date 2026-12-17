import re

from ch13_2_wiring_the_rag_pipeline import (
    FlanGenerator, MiniLMEncoder, Pipeline, quote_first_passage, render,
)


if __name__ == "__main__":
    question = "For a weekday order from Bay 7, when does its depot stop accepting same-day orders?"
    pipeline = Pipeline(MiniLMEncoder())
    generator = FlanGenerator()
    baseline = pipeline.run(question, generator)
    print("Single pass:", baseline.packed, "->", baseline.answer)

    route = pipeline.run("Which depot processes orders from Bay 7?", quote_first_passage)
    assert route.packed == ("routing/r1/1",)
    route_id = route.packed[0]
    found = re.fullmatch(r"Orders from Bay 7 are processed by (Depot [A-Z])\.",
                         pipeline.chunks[route_id])
    if found is None:
        raise ValueError("Routing evidence does not resolve Bay 7")
    depot = found[1]
    print("Routing record:", route_id, "->", depot)

    policy = pipeline.run(f"What is the {depot} weekday cutoff for same-day dispatch?",
                          quote_first_passage)
    assert policy.packed == ("handbook/r2/3",)
    source_ids = (*route.packed, *policy.packed)
    evidence = [(name, pipeline.chunks[name]) for name in source_ids]
    print("Two-hop model:", source_ids, "->", generator(render(question, evidence)))

    pattern = rf"{re.escape(depot)} weekday orders close at (\d{{2}}:\d{{2}}) for same-day dispatch\."
    cutoff = re.fullmatch(pattern, pipeline.chunks[policy.packed[0]])
    if cutoff is None:
        raise ValueError("Cutoff evidence does not match the routed depot")
    print("Structured answer:", depot, cutoff[1], source_ids)
