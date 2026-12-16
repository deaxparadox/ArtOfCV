# 1.10 Prompt caching and the cost of repeated input

Hundreds of Alder requests repeat the same instructions, tool descriptions, and examples. The first line that changes is usually the question. The team already shortened answers, as discussed in [Section 1.9](QA-1.9-streaming-latency-and-cost.md). Now it wants to spend less time and money processing input it has sent before.

## Reuse the processing of a common prefix

**Prompt caching** reuses eligible computation from processing an input prefix, the uninterrupted sequence at the beginning of the rendered prompt. During [prefill](QA-1.9-streaming-latency-and-cost.md), a typical autoregressive transformer computes intermediate values used by its attention mechanism, the part that selects useful information from earlier tokens. These **key-value (KV) states** help later tokens attend to that earlier input. During one generation, the model can use them as it appends tokens. With prefix caching, compatible later requests can reuse states already computed for a shared beginning.

Consider two depot questions. In one layout, the instructions and examples come first and remain identical. The authorized evidence and current question come later and differ. In a second layout, a request-specific timestamp precedes the instructions. Even though the common instructions appear in both requests, the timestamp breaks the shared beginning early. The later tokens now follow different input. That is why exact prefix-based systems can miss when an application inserts a seemingly harmless per-request header at the front.

```text
A: [shared rules and examples][A excerpt][A question]
B: [shared rules and examples][B excerpt][B question]
   |------ possible reuse ---|

A: [request A timestamp][shared rules][A excerpt]
B: [request B timestamp][shared rules][B excerpt]
   early difference limits the shared prefix
```

The provider compares the rendered prompt, which can include roles, tool definitions, output schemas, and other content in provider-specific order. A match can still depend on eligibility thresholds, cache placement and lifetime, and the model version. Some modes charge for writing a cache entry. Consult the specific provider's usage fields for the number of tokens it actually reused. A fresh or ineligible request can show zero cached tokens even if it resembles one sent earlier.

Prompt caching reuses input processing. The model still generates the answer for the current input. An **answer cache** stores a prior answer and can return that text directly. Alder can change a depot policy and keep reusable instructions in a stable prefix while fetching the latest authorized excerpt each time. Reusing entire answers calls for a stronger policy for permissions, source versions, and invalidation.

## Account for cached tokens once

Assume an illustrative rate of $2 per million ordinary input tokens, $0.50 per million cached input tokens, and $8 per million output tokens, with no separate cache-write charge. In a 2,400-input-token request, the provider reports 1,800 cached tokens. Subtract them from the total before charging the ordinary input rate. The remaining 600 input tokens are ordinary. At 180 output tokens, the total is `(600 × 2 + 1800 × 0.50 + 180 × 8) / 1_000_000`, or $0.00354.

The local Python 3.13 example uses `Decimal` for exact decimal arithmetic with these rates. `estimate_cost` accepts provider-style totals and validates that cached tokens are a subset of the input. It then adds three counts multiplied by their respective rates and divides by one million. This calculates the invoice portion for the simplified read-only pricing model. It does not create a provider cache or measure speed.

Run [`ch1_10_prompt_caching.py`](code/ch1_10_prompt_caching.py) from `docs/RAG/code` with `.venv/bin/python ch1_10_prompt_caching.py`.

```python
from decimal import Decimal


def estimate_cost(input_tokens: int, cached_tokens: int, output_tokens: int) -> Decimal:
    if not 0 <= cached_tokens <= input_tokens or output_tokens < 0:
        raise ValueError("Invalid token counts")

    ordinary_tokens = input_tokens - cached_tokens
    ordinary_charge = ordinary_tokens * Decimal("2.00")
    cached_charge = cached_tokens * Decimal("0.50")
    output_charge = output_tokens * Decimal("8.00")
    return (ordinary_charge + cached_charge + output_charge) / 1_000_000


def main() -> None:
    cold = estimate_cost(2400, 0, 180)
    warm = estimate_cost(2400, 1800, 180)
    assert cold == Decimal("0.00624")
    assert warm == Decimal("0.00354")
    assert cold - warm == Decimal("0.00270")
    assert estimate_cost(100, 100, 0) == Decimal("0.00005")
    print(f"No reuse: ${cold:.5f}")
    print(f"1800 cached input tokens: ${warm:.5f}")
    print(f"Difference: ${cold - warm:.5f}")


if __name__ == "__main__":
    main()
```

```text
No reuse: $0.00624
1800 cached input tokens: $0.00354
Difference: $0.00270
```

The difference, $0.00270, comes entirely from pricing 1,800 tokens at $0.50 instead of $2 per million. To measure whether a layout also improves latency, issue comparable requests with a stable prefix, then move a per-request field ahead of it in a controlled comparison. Use the provider's reported cached tokens and compare first-text latency across repeated runs under similar load. A single pair of measurements can reflect queueing or network changes.

## Try it yourself

A developer puts a changing policy version tag in the first message to make logs easier to scan. Which request layout preserves the useful prefix without hiding the version from the model?

**Solution.** Put stable application rules and examples first. Send the version with the corresponding evidence in the variable portion. The model still sees the applicable version, the service can log it separately, and eligible requests can retain a longer shared beginning.

This reduces repeated work for a chosen model. [Section 1.11](QA-1.11-model-selection.md) asks which model Alder should choose in the first place.

## Sources

- [Prompt caching: How prefix matching works](https://developers.openai.com/api/docs/guides/prompt-caching#how-prefix-matching-works). Documents prefix reuse, eligibility, placement, and provider accounting.
- [LLM Inference Benchmarking: Fundamental Concepts](https://developer.nvidia.com/blog/llm-benchmarking-fundamental-concepts/). Describes prefill and cached key-value state in model inference.
- [OpenAI API Pricing](https://developers.openai.com/api/docs/pricing). Shows distinct per-token categories, including plans with cache-write pricing.

Verified on: 2026-12-16
