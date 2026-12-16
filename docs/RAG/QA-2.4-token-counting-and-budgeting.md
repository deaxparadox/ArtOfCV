# 2.4 Counting tokens and budgeting the assembled input

Alder's client now stops retrying invalid requests. A new failure still appears on long support threads. The logs call one prompt “70 words,” but the request is over the model's input budget. Counting headlines and spaces worked for the engineer reading the transcript. It tells the service too little about the sequence it actually sends.

## Calculate the real constraint first

[Section 1.1](QA-1.1-next-token-prediction.md) showed that a tokenizer maps text to a sequence of IDs. The count is the number of IDs for the target encoding. It depends on the text, including spaces, punctuation, and language. An ASCII depot code can split into many pieces despite being one word. [Section 1.4](QA-1.4-context-window.md) allocated a fixed evidence budget from illustrative counts. Here, we count the candidate request as it is assembled.

Suppose a model plan has a shared window of 100 tokens, a separate input ceiling of 85, and a maximum generation allowance of 40. Alder reserves 30 tokens for generation. The input budget is the smaller of the input ceiling and 100 minus 30, so 70. If the requested output reserve exceeds the model's generation allowance, choose a smaller valid reserve or another model. For a reasoning model, account for output tokens the provider counts even when the customer never sees them. In this example we use one small, fictional plan. Production limits depend on the model and endpoint.

## Count the complete candidate before keeping it

Keep the question and instructions, then pack the mandatory cutoff excerpt. In the example, `render` joins the instructions, the employee's question, an evidence label, and the selected excerpts into one string. The `count_input` function encodes that string with the fixed `cl100k_base` encoding and returns the length. The mandatory request contains 50 tokens. Next, `[*selected, passage]` builds a candidate list with the new passage while leaving the previous list intact. Adding the long booking note would increase the entire request to 136 tokens, so we discard that candidate. The subsequent carrier note grows the whole request to 64 tokens, which fits. Counting the assembled candidate includes the labels and newlines and avoids assuming independent token counts add up exactly at boundaries.

Alder prioritizes the applicable cutoff over optional material. The example reports a failure if that required excerpt cannot fit. A caller can trim optional conversation history, retrieve a shorter excerpt that keeps the applicable policy intact, or explain that it cannot answer from the available evidence. Blindly truncating the end of the request can remove an effective date or part of a condition.

This is a Python 3.13 plaintext experiment with `tiktoken==0.12.0`, installed in [Section 1.1](QA-1.1-next-token-prediction.md). From `docs/RAG/code`, point the encoding cache into the local environment before running.

```bash
mkdir -p .venv/work .venv/tokenizer-cache
export TMPDIR="$PWD/.venv/work"
export TIKTOKEN_CACHE_DIR="$PWD/.venv/tokenizer-cache"
```

Run [`ch2_4_token_counting_and_budgeting.py`](code/ch2_4_token_counting_and_budgeting.py) from `docs/RAG/code` with `.venv/bin/python ch2_4_token_counting_and_budgeting.py`.

```python
import tiktoken


RULES = "Answer from the supplied policy. Cite the source ID."
QUESTION = "Can Depot A ship an order received at 16:05 on a weekday?"
REQUIRED = "[A-2026] Depot A weekday dispatch cutoff: 16:00."
BOOKING = "[X-2026] " + (
    "The booking process includes route selection and carrier confirmation. " * 8
)
CARRIER = "[C-2026] Carrier desk closes at 17:00."


def render(passages: list[str]) -> str:
    return "\n".join([f"Rules: {RULES}", f"Question: {QUESTION}", "Evidence:", *passages])


def count_input(encoding: tiktoken.Encoding, passages: list[str]) -> int:
    return len(encoding.encode_ordinary(render(passages)))


def pack(
    encoding: tiktoken.Encoding, budget: int, required: str, optional: list[str]
) -> tuple[list[str], list[int]]:
    selected = [required]
    counts = [count_input(encoding, selected)]
    if counts[0] > budget:
        raise ValueError("Required policy does not fit")
    for passage in optional:
        candidate = [*selected, passage]
        size = count_input(encoding, candidate)
        counts.append(size)
        if size <= budget:
            selected = candidate
    return selected, counts


def main() -> None:
    encoding = tiktoken.get_encoding("cl100k_base")
    window, input_ceiling, output_ceiling, output_reserve = 100, 85, 40, 30
    assert 0 < output_reserve <= output_ceiling
    budget = min(input_ceiling, window - output_reserve)
    selected, counts = pack(encoding, budget, REQUIRED, [BOOKING, CARRIER])
    assert selected == [REQUIRED, CARRIER]
    assert counts == [50, 136, 64]
    print("Input budget:", budget)
    print("Attempted request sizes:", counts)
    print("Final input tokens:", count_input(encoding, selected))

    try:
        pack(encoding, 49, REQUIRED, [])
    except ValueError as error:
        print("Rejected:", error)
    else:
        raise AssertionError("Required policy exceeds the 49-token budget")


if __name__ == "__main__":
    main()
```

```text
Input budget: 70
Attempted request sizes: [50, 136, 64]
Final input tokens: 64
Rejected: Required policy does not fit
```

The counts describe the plaintext in this experiment. A chat endpoint may also count message framing, roles, tools, schemas, and multimodal input. Use the provider's full-input counting endpoint when available, especially near a hard limit. Otherwise use the documented encoder and rendering rules where possible, keep a measured margin, and compare estimated counts against returned usage. Avoid repeatedly calling a remote count endpoint for every optional passage when a local estimate can screen candidates and one full count can confirm the final request. If the final check finds it too large, remove optional material and recount while preserving the required evidence.

## Try it yourself

A new tool schema adds the equivalent of 12 input tokens to Alder's final 64-token request. Keep the 70-token budget and assume that this fixed addition raises all candidate sizes by exactly 12. What can the service keep?

**Solution.** The entire 76-token input now exceeds the budget. The cutoff-only request grows from 50 to 62, so discard the optional carrier note and retain the source necessary to answer. The caller should remeasure real provider input after changing tools because serialization can affect the count.

After the request fits, its answer still needs a trustworthy boundary. [Section 2.5](QA-2.5-validating-model-outputs.md) validates the returned shape and the citations for the current request.

## Sources

- [tiktoken 0.12.0](https://pypi.org/project/tiktoken/0.12.0/), 2025. Documents the tokenizer used by the local experiment.
- [Counting tokens](https://developers.openai.com/api/docs/guides/token-counting). Documents a complete input count that includes roles, boundaries, tools, and other API inputs.
- [Understanding and counting tokens](https://help.openai.com/en/articles/4936856-understanding-and-counting-tokens). Explains differences among plain-text counting, request usage, and output limits.

Verified on: 2026-12-16
