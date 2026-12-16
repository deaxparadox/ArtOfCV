# 1.11 Choosing a model for the work it has to do

Alder has two representative tickets. The first asks for Depot A's weekday cutoff and comes with the one handbook sentence needed to answer. The second asks whether a shipment qualifies when the depot handbook, a holiday bulletin, and a carrier exception apply on different dates. The same answer generator could handle both. Should the team pay for the same capability on every request?

## Size, family, and serving arrangement

A **model family** groups related models or versions. A family can offer several sizes or versions tuned for different workloads. A common size measure is parameter count, the number of learned numerical values discussed in [Section 1.2](QA-1.2-parametric-and-retrieved-knowledge.md). A smaller model with comparable architecture and numeric precision generally needs less memory for its weights. Actual serving memory also includes intermediate values and other runtime costs. Latency depends on hardware, implementation, batch size, prompt length, and how many tokens the model generates. Parameter count by itself does not establish how well a model reads the holiday bulletin. Some architectures also activate only a subset of their total parameters for each token. Compare total and active counts only when the distinction applies.

An **open-weight** release provides downloadable model parameters under a license. Check what that license allows, what data may be sent where, what hardware is required, and who operates the service. A **hosted API** describes how an application accesses a running model over a network. It can serve open weights or weights available only through a vendor. With self-hosting, Alder controls deployment and capacity and must handle scaling, maintenance, and failures. With an external hosted API, the provider manages serving, while Alder still has to understand latency, usage pricing, data handling, and version changes.

A **reasoning model** in this context is one trained or configured to devote additional generation-time computation to solving a problem before presenting a final answer. Some hosted APIs report internal **reasoning tokens** that count toward output usage, even though the user sees only the final answer. One documented example of an open-weight reasoning family is OpenAI's gpt-oss release, offered in two sizes under the Apache 2.0 license. The same model family can therefore vary along size, deployment, and reasoning dimensions. None of those dimensions determines whether the model has the actual Depot A policy. The service still has to supply applicable evidence.

## Compare candidates on the ticket queue

For a lookup ticket, the model must copy the correct time, scope it to the depot and weekday, and cite the supplied passage. For the exception ticket, it has to establish which date and depot apply, reconcile the precedence rules, and decline a firm conclusion if a required fact is missing. The extra time spent reasoning can be useful in the latter case. It can also increase [time to first text and output cost](QA-1.9-streaming-latency-and-cost.md). Measure those outcomes together.

| Ticket group | What a successful answer demonstrates |
|---|---|
| Direct policy lookup | Uses the applicable passage and reproduces the value and citation accurately |
| Multiple dated policies | Selects the policy in effect on the order date and explains why |
| Missing or conflicting evidence | Requests the needed fact, reports the conflict, or abstains |
| Tool-required lookup | Requests the correct authorized lookup and uses the result effectively |

To compare generators, start with the same source passages, questions, and answer requirements. Use each model's correct message format and supported structured-output controls. Record the model version, total tokens, first-text time, final latency, answer correctness, evidence support, and how often it abstains appropriately. Keep direct lookups separate from conflicts when inspecting results. A large majority of easy examples can hide failures in the small group that matters most to customer commitments. Repeat the comparison through the full pipeline when a candidate also decides whether to call the retriever. Fixing the evidence in the first comparison isolates generation. Allowing each model to call tools in the second reveals whether the complete workflow can obtain and use that evidence.

Alder can start with a straightforward model for the lookup path if it meets the acceptance threshold. A model with stronger measured performance on exceptions can handle the cases that justify the extra cost. The application needs an observable routing criterion, such as multiple effective-date records or an explicitly conflicting rule. If the selected model repeatedly misses exceptions, evaluate the routing rule as well as the generator.

## Try it yourself

Two candidates tie on a set dominated by weekday cutoff lookups. The cheaper model handles all lookups well but makes unsupported commitments on the only two holiday conflicts. What would you do before choosing the default for all tickets?

**Solution.** Expand and label the holiday and conflict cases so their accuracy and abstention can be evaluated separately. Compare both candidates with the same applicable passages. If the difference holds, test routing conflict cases to the stronger candidate and record how often the router misses them. The comparison should weight the cost of an unsupported commitment alongside model latency and price.

Alder can now trace a cutoff answer back through the generation settings, input, and evidence used to produce it. That trace gives the team a way to improve the service one decision at a time. [Chapter 2](QA-2-working-with-llm-and-data-apis.md) turns those decisions into API calls a backend can execute and observe.

## Sources

- [Introducing gpt-oss](https://openai.com/index/introducing-gpt-oss/), OpenAI, August 2025. Documents an open-weight reasoning family, its two sizes, and its license.
- [Reasoning models](https://developers.openai.com/api/docs/guides/reasoning). Describes internal reasoning tokens, output budgets, and provider usage accounting.
- [LLM Inference Benchmarking: Fundamental Concepts](https://developer.nvidia.com/blog/llm-benchmarking-fundamental-concepts/). Describes serving variables that affect latency and throughput.

Verified on: 2026-12-16
