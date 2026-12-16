# 1.4 The context window and the evidence budget

Alder's new assistant now fetches the handbook, but long support conversations revive the old problem. A colleague asks again about Depot A at 16:05. Search returns the current cutoff, yet the final request contains seven prior messages and a long returns policy. The applicable passage gets squeezed out when the application assembles the input.

## Work out what can fit

The **context window** is the maximum token span the model can work with while processing a request and generating a response. In a model with a shared input-and-output window, the input plus the generated tokens must stay within that span. A service may also impose separate ceilings on input or output. Check the specific model and endpoint before dividing up your budget.

The input includes the application's instructions, the conversation history it carries forward, the current question, and the retrieved excerpts. Message framing and tool definitions can add tokens too. [Section 1.1](QA-1.1-next-token-prediction.md) counted plain text using a tokenizer. For an API call, count the complete rendered input if the provider supports doing so. An **output reserve** is the space the application plans to leave for generation. Reasoning tokens can consume some of that space on models that produce them. [Section 1.11](QA-1.11-model-selection.md) returns to that distinction.

Use a deliberately small shared window of 500 tokens. The instructions, history, question, and framing take 300. Reserve 90 for the response. The evidence budget is now `500 - 300 - 90 = 110`. The first search hit is an old passage of 120 tokens. Including it would exceed the evidence budget. If the application stops at the first oversized match, it loses all the evidence. Skipping that passage lets it try the next one, the current 65-token cutoff. It fits and leaves 45 tokens. A 40-token carrier note can fit after that, leaving 5. In production, eligibility and freshness filters should exclude superseded policies before packing. This example allows an oversized old hit to show the separate budget decision.

## Build the packing rule

`remaining` initially holds the entire evidence budget. When it is negative, the mandatory input plus the output reserve already exceeds the window. The caller must shorten the input or choose a different plan. The loop receives ranked pairs of passage ID and token cost. If a passage is too large, `continue` skips it and lets the loop consider later passages. Adding an ID records which passage fits, and subtracting its cost prevents later passages from spending the same space again.

The example uses Python 3.13 and fixed illustrative counts. Each count assumes that the passage's label and separators were already included. Costs must be nonnegative. Real tokenizers can merge across text boundaries, so count the final assembled request before sending it. A fit check alone cannot guarantee the presence of required evidence. If the applicable passage is still absent, obtain a shorter complete excerpt or abstain.

Run [`ch1_4_context_window.py`](code/ch1_4_context_window.py) from `docs/RAG/code` with `.venv/bin/python ch1_4_context_window.py`.

```python
def pack_evidence(
    window: int,
    fixed_input: int,
    output_reserve: int,
    ranked_passages: list[tuple[str, int]],
) -> tuple[list[str], int]:
    remaining = window - fixed_input - output_reserve
    if remaining < 0:
        raise ValueError("Mandatory input and output reserve exceed the window")

    selected = []
    for passage_id, token_cost in ranked_passages:
        if token_cost > remaining:
            continue
        selected.append(passage_id)
        remaining -= token_cost
    return selected, remaining


def main() -> None:
    passages = [("old-A", 120), ("current-A", 65), ("carrier-note", 40)]
    selected, remaining = pack_evidence(500, 300, 90, passages)
    assert (selected, remaining) == (["current-A", "carrier-note"], 5)
    assert pack_evidence(500, 350, 90, passages) == (["carrier-note"], 20)
    print("Selected:", selected)
    print("Evidence tokens left:", remaining)

    try:
        pack_evidence(500, 420, 90, passages)
    except ValueError as error:
        print("Rejected:", error)
    else:
        raise AssertionError("Expected the oversized fixed input to fail")


if __name__ == "__main__":
    main()
```

```text
Selected: ['current-A', 'carrier-note']
Evidence tokens left: 5
Rejected: Mandatory input and output reserve exceed the window
```

## Fitting and finding are different

Now suppose a larger plan can fit the whole handbook, alongside a long collection of unrelated policies. The relevant sentence may still be hard for the model to use. Liu and colleagues moved the relevant evidence among positions in otherwise similar inputs. On the tasks and models they studied, performance was often better near the beginning or end than in the middle. This is one sense in which **effective context** can be smaller than the advertised window. The advertised limit describes how many tokens the model accepts. Effective context describes what it can use reliably on a particular task.

For Alder, test this by moving the same current cutoff passage from near the front to the middle of a fixed-length request. Keep the question, model, and surrounding material consistent across comparisons. Score whether the answer uses and cites the applicable rule. The result helps choose an evidence layout for this workload.

## Try it yourself

A new conversational turn grows the fixed input from 300 to 350 tokens. With the same window, reserve, and candidates, what will the example retain?

**Solution.** The evidence budget becomes 60. Both the 120-token old passage and the 65-token current one are skipped. Only the 40-token carrier note fits. The system now has room for a response, but it has lost the cutoff. Removing 5 tokens from optional history would make the 65-token passage possible again. Otherwise shorten the excerpt without losing its scope, or abstain.

Once the applicable evidence fits, the model still needs a clear account of how to use it. [Section 1.5](QA-1.5-prompts-and-roles.md) builds that request.

## Sources

- [Understanding and counting tokens](https://help.openai.com/en/articles/4936856-understanding-and-counting-tokens). Explains complete input counts, framing, context limits, and output limits.
- [Lost in the Middle: How Language Models Use Long Contexts](https://aclanthology.org/2024.tacl-1.9/), Liu et al., 2024. Tests how evidence position affects performance in long inputs.
- [Reasoning models: Controlling costs](https://developers.openai.com/api/docs/guides/reasoning#controlling-costs). Documents output budgeting when internal reasoning tokens are counted.

Verified on: 2026-12-16
