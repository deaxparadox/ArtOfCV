# 5.9 When retrieval-augmented generation earns its place

At the dispatch desk, Alder’s employee needs a yes-or-no decision about order 0712. The order database has the recorded intake time, the depot, the applicable threshold, and the rule for appointments. The handbook explains the policy in prose and shares much of the customer’s phrasing. If the team sends several passages to a language model and asks it to decide, it has turned a fully specified comparison into an uncertain one.

## Use the authority the decision depends on

For the dispatch decision, the service can read the authoritative fields and apply a deterministic rule. If the policy says orders must arrive before 15:30, compare the intake time to that time in the applicable timezone. A template can insert the resulting decision and source. If an assistant adds a friendly explanation, the decision should already be made. Search plus generation can still help a supervisor understand what the rule means, reconcile relevant exceptions, or find where it was documented. The flexibility is useful when the product needs interpretation or synthesis from changing, distributed evidence.

Some requests already supply the necessary text. A message rewrite can use the user’s draft directly. A comparison of two known policy excerpts can include both if they fit and the caller is allowed to read them. A stable response to a common question might be served by a maintained answer or direct record lookup. Plain search can serve a request to open the evidence. In all these cases, adding a broad retrieval stage creates work and failure points. Ask what evidence it would supply that the simpler path lacks.

## Find where an answer would have to come from

No architecture can retrieve an authoritative correction that nobody has published. If the new warehouse has no written policy, a broader index can return plausible analogies from another site. Those analogies cannot authorize a customer commitment. The useful behavior is to report the gap, clarify the intended site, or escalate to someone empowered to decide. If policy text exists but cannot be processed or sent under the organization’s rules, fix that data boundary first. An unreviewed collection can contain conflicting, obsolete, or restricted passages. Retrieval increases the amount of material the generator has access to, so it inherits the collection’s problems.

The answer can be unfit to automate even when all the documents exist. A special shipment exception may require a supervisor’s judgment or approval. Search can surface and explain the relevant evidence for that person. The service should still enforce who can approve the change. Tools, retrieval, and generated explanations can be confined to the parts that have clear authority and measurable outcomes, as in the scenarios in [Section 5.6](QA-5.6-choosing-rag-or-alternatives.md).

## Compare with a baseline that completes the job

Alder can run two versions on the same approved test tickets. One shows an exact record or policy link. The other retrieves passages and synthesizes an answer. Measure the fraction of tickets actually resolved, the rate of unsupported commitments, and the time the user waits. Separate cases that need one lookup from cases that need several pieces of evidence. A small gain in the first category may not justify extra latency or maintenance, while a demonstrable gain in multi-document synthesis may justify a narrower retrieval path.

Before shipping the broader path, test cases where evidence is missing, the published policy changed, and an employee lacks access. The system needs appropriate abstention and eligibility behavior as well as quality on readily answerable questions. If the stage adds cost without improving a relevant product measure, keep the simpler design and retain the evaluation set. It will tell you when demand has shifted enough to reconsider.

## Try it yourself

Alder’s assistant gets a request to compare three exceptions from different manuals. The same employee then asks it to authorize one shipment based on that comparison. Where could RAG help, and where should a separate workflow take over?

**Solution.** It can retrieve the authorized clauses and explain the differences with citations. The workflow that authorizes the shipment must evaluate the applicable fields and approval rules using the responsible service or person. Evaluate those responsibilities separately so a fluent comparison cannot be mistaken for approval.

[Section 5.10](QA-5.10-reading-the-roadmap.md) uses these decisions to navigate the rest of the book, starting with the sources needed for a first working pipeline.

## Sources

- [Building effective AI agents](https://www.anthropic.com/research/building-effective-agents), Anthropic, 2024. Discusses matching workflow complexity to tasks and measuring the trade-off in cost and latency.
- [Comparing Retrieval Augmented Generation and fine-tuning](https://docs.aws.amazon.com/prescriptive-guidance/latest/retrieval-augmented-generation-options/rag-vs-fine-tuning.html), AWS Prescriptive Guidance. Describes when RAG is appropriate and the costs associated with external knowledge retrieval.
- [Enabling Large Language Models to Generate Text with Citations](https://aclanthology.org/2023.emnlp-main.398/), Gao et al., 2023. Studies answer correctness and citation support as distinct evaluation targets.

Verified on: 2026-12-17
