# 1.9 Streaming, latency, and token-based pricing

Alder's assistant is now answering from the right policy. During a demo, a support engineer waits nearly two seconds before receiving anything. The team enables streaming. Text appears sooner, while the complete answer still arrives at about the same time. To explain the improvement, measure what arrived and when.

## Put two clocks on the user experience

**Streaming** sends incremental events while work is still in progress. A text **delta** is the new piece of text an event adds. Delta boundaries need not match token boundaries. Other events can signal that a response started, that a tool call is underway, or that the response ended. Some HTTP APIs, including OpenAI's Responses streaming interface, send these updates using **Server-Sent Events (SSE)**, a server-to-client stream of events over HTTP.

**Time to first token (TTFT)** measures how long the caller waits for the first output token. At the application boundary, the first nonempty text delta is a practical proxy for the first visible model output. **End-to-end latency** measures the time until completion at a specified boundary. Here, completion means the user-facing application receives the terminal event. Separately measuring time until the last text delta can show whether final validation or transport accounts for the gap. Record the starting boundary as well. Timing from the provider request excludes earlier retrieval. Timing from the user's submission includes it.

```text
submit -> retrieve -> request model -> first text -> done
   |                                      |
   +---------- first-text latency --------+
   |
   +---------------- end-to-end latency ----------------+
```

For a policy answer, retrieval, a queue at the model provider, transport, and **prefill** all precede the first visible token. Prefill is the model's processing of the input before the iterative generation phase. [Section 1.8](QA-1.8-tool-calling.md) adds another possible delay before the final text: the model proposes a tool call and waits while the service looks up the evidence. Display a progress event such as “Checking the handbook” if that helps the reader. Count it separately from the model's first text.

## Trace an event stream

The Python 3.13 fixture replays ordered events with integer timestamps measured in milliseconds from submission. It does not sleep, make a request, or benchmark a model. `first_text_ms` starts at `None` because no visible text has arrived. The first nonempty text event changes it to 780. Later deltas append to `pieces` while leaving that timestamp alone. Only a `completed` event supplies the success timestamp. If the connection closes before that event, the function returns an incomplete state and preserves the partial text for the caller to handle. The local event names are simplified and separate from any provider's event schema.

Run [`ch1_9_streaming_latency_and_cost.py`](code/ch1_9_streaming_latency_and_cost.py) from `docs/RAG/code` with `.venv/bin/python ch1_9_streaming_latency_and_cost.py`.

```python
def collect_stream(events: list[tuple[int, str, str]]) -> tuple[str, int | None, int | None]:
    first_text_ms = None
    pieces = []
    for elapsed_ms, kind, text in events:
        if kind == "delta" and text:
            if first_text_ms is None:
                first_text_ms = elapsed_ms
            pieces.append(text)
        elif kind == "completed":
            return "".join(pieces), first_text_ms, elapsed_ms
    return "".join(pieces), first_text_ms, None


def main() -> None:
    events = [
        (250, "status", "Checking the handbook"),
        (760, "delta", ""),
        (780, "delta", "Depot A"),
        (1420, "delta", " has a weekday cutoff of 16:00."),
        (1820, "completed", ""),
    ]
    answer, first_ms, end_ms = collect_stream(events)
    partial, partial_first_ms, partial_end_ms = collect_stream(events[:3])
    assert (first_ms, end_ms) == (780, 1820)
    assert (partial, partial_first_ms, partial_end_ms) == ("Depot A", 780, None)
    assert collect_stream([(12, "completed", "")]) == ("", None, 12)
    print(answer)
    print(f"First text: {first_ms} ms, complete: {end_ms} ms")
    print(f"Interrupted stream: {partial!r}, complete: {partial_end_ms is not None}")


if __name__ == "__main__":
    main()
```

```text
Depot A has a weekday cutoff of 16:00.
First text: 780 ms, complete: 1820 ms
Interrupted stream: 'Depot A', complete: False
```

The status event at 250 ms did not move the first-text clock. The successful request ended at 1820 ms, so 1040 ms passed from first text to completion. Buffering the same synthetic response until the end would delay the first visible text to completion. In a real service, instrument both metrics. If the answer must pass a [Section 1.7](QA-1.7-structured-outputs.md) validation check before it can trigger an action or display a verified citation, buffer that final result until it can be validated.

## Price the work the provider counted

Assume for illustration that the provider charges $2 per million input tokens and $8 per million output tokens. If the request uses 2,400 input tokens and 180 output tokens, the token charge is `(2400 × 2 + 180 × 8) / 1_000_000 = $0.00624`. These are example rates. The actual account can charge separately for tools or other usage, and multi-call flows must sum the usage of each call. Use measured usage fields from the provider. Counting deltas would confuse delivery chunks with token units, and counting displayed text alone can miss internal reasoning tokens.

## Try it yourself

A change reduces retrieval from 250 ms to 100 ms. In the fixture's sequential path, assume all later work stays the same. What happens to both user-facing clocks? What if only the final generation phase gets 150 ms faster after first text?

**Solution.** Faster retrieval moves both clocks 150 ms earlier because both wait for retrieval. The first-text mark becomes 630 ms and completion 1670 ms. Speeding up only the part after first text leaves that clock at 780 ms and moves completion to 1670 ms.

Alder pays to process the same instructions on many requests. [Section 1.10](QA-1.10-prompt-caching.md) asks when that repeated work can be shared.

## Sources

- [Streaming API responses](https://developers.openai.com/api/docs/guides/streaming-responses). Documents SSE, output text deltas, and provider stream events.
- [LLM Inference Benchmarking: Fundamental Concepts](https://developer.nvidia.com/blog/llm-benchmarking-fundamental-concepts/). Defines prefill, time to first token, and end-to-end inference latency.
- [OpenAI API Pricing](https://developers.openai.com/api/docs/pricing). Provides a real example of separate input, output, and cached input rates.

Verified on: 2026-12-16
