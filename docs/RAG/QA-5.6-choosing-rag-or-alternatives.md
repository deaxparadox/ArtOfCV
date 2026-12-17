# 5.6 Choose between RAG, fine-tuning, long context, tools, and search

Alder’s support team gets five requests in one morning. Someone wants the latest weekday cutoff. Another wants to read the original policy. A supervisor asks for a comparison across three authorized documents they already selected. A customer wants to know whether order 0712 has actually shipped. Finally, the support team wants all replies to follow the same approved format. A single “use RAG” rule gives these very different jobs the same expensive workflow.

## Find out which information the answer depends on

For the cutoff question, the system needs a current policy from a large collection and must turn it into an answer. Retrieving the relevant section and giving it to a model fits the task. If the user asks to open the handbook, ranked links and excerpts already fulfill the request. Plain search also gives technically minded users direct control when they want to inspect the full result set.

For the supervisor’s comparison, the three documents are already identified. **Long-context prompting** places a large body of text directly in the model input. The application can supply those complete documents if the model accepts the input and can use it effectively. This avoids losing a key paragraph to candidate selection. Large inputs cost tokens and can make relevant details difficult to find. [Section 1.4](QA-1.4-context-window.md) described evidence-position effects. For a small, known set, compare a complete-context baseline with retrieval before adding an index for that workflow.

Order 0712’s current shipping status belongs to a live system. A structured read operation can take an order ID and return an authoritative state. [Section 1.8](QA-1.8-tool-calling.md) showed how the application can let a model request a tool call. A fixed backend flow can also call the order API when the user selects the order. If the tool result becomes evidence for a generated explanation, tool use and retrieval augmentation coexist. Tools also give applications ways to carry out actions. The permissions and validation for an action should live in the service, even when a model proposes it.

**Fine-tuning** adapts a trained model by updating weights, or by training additional parameters attached to it, on task examples. It can help with behavior such as the way Alder formats status explanations, if prompt and schema controls alone do not meet that requirement. It takes representative training data and an evaluation set. When the handbook changes, the service can update the separate evidence store and keep its tuned response style. A model’s ability to emit a consistent format still needs [application-side validation](QA-2.5-validating-model-outputs.md).

| User needs | Baseline to evaluate | Failure to look for |
|---|---|---|
| Current explanatory answer across a large handbook | Retrieve applicable passages, then generate | Stale, missing, or misquoted evidence |
| Open the policy and inspect it | Plain search with versioned links | Poor ranking or missing results |
| Compare three known, authorized policies | Supply all three to the model if they fit | Missed details in long input |
| Look up live state for a particular order | Call the authorized order API | Wrong order, stale read, or inadequate permissions |
| Follow a consistent format | Use a prompt and schema, then evaluate fine-tuning if needed | Correct-looking output with incorrect content |

## Combine the mechanisms where the question requires it

“Can order 0712 still make today’s dispatch?” may require the order’s intake time and depot from the order API, the applicable dispatch policy from the handbook, and a deterministic comparison of the intake time against the cutoff. If the structured API already exposes the governing cutoff, use it. A generated response can explain the result and cite the source. The application should be able to justify the customer commitment even when the model phrases it differently. Measure the work that each added step does. A second search call or a larger context is justified by better outcomes on representative cases, not by the label attached to the architecture.

## Try it yourself

A team proposes fine-tuning on last year’s handbook to fix unsupported answers and also improve the response format. Which part of the goal can it evaluate as a behavior change, and which part requires access to current evidence?

**Solution.** Evaluate the response format on representative held-out examples, with a schema check and the same supplied evidence across candidates. Historical training data cannot supply this year’s currently effective cutoff. Retrieve the versioned policy or read a structured current value, and test freshness and support independently.

Once Alder chooses retrieval for the handbook path, it can decide how much complexity that path needs. [Section 5.7](QA-5.7-rag-architecture-paradigms.md) follows the failures that motivate more elaborate architectures.

## Sources

- [Comparing Retrieval Augmented Generation and fine-tuning](https://docs.aws.amazon.com/prescriptive-guidance/latest/retrieval-augmented-generation-options/rag-vs-fine-tuning.html), AWS Prescriptive Guidance. Discusses deployment trade-offs and cases where retrieval and fine-tuning can be combined.
- [Lost in the Middle: How Language Models Use Long Contexts](https://aclanthology.org/2024.tacl-1.9/), Liu et al., 2024. Studies the effect of document position in long inputs.
- [Can Long-Context Language Models Subsume Retrieval, RAG, SQL, and More?](https://arxiv.org/abs/2406.13121), Lee et al., 2024. Benchmarks long-context approaches on tasks involving retrieval and reasoning.
- [Function calling](https://developers.openai.com/api/docs/guides/function-calling), OpenAI. Describes the model–application exchange for external data and actions.

Verified on: 2026-12-17
