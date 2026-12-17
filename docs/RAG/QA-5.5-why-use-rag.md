# 5.5 What RAG buys when the evidence keeps changing

Alder moves Depot A’s weekday cutoff from 16:00 to 15:30. Two supervisors ask the assistant after the policy starts. The first gets the old time, with a link to the old handbook. The second asks in a newly updated workspace and gets the new time. The service called the same model. The difference is in what evidence it could retrieve, when that evidence became searchable, and whether it was appropriate to show it.

## Freshness belongs to the data path

When the source changes, a prompt-based system can use the revised record without retraining the generator for the new fact. A change still has to make its way through the system. The revised passage must be ingested, made visible to search, and selected for the relevant effective date. If the service caches previously generated replies, that cache must also respect the policy version. A retrieval index that refreshes asynchronously can make the newly stored passage visible only after a delay. A timestamp in the answer is helpful only when it reflects the version actually used.

The original RAG paper tested the same trained model against Wikipedia indexes from 2016 and 2018 and used questions whose answers changed between those years. Results were better when the question’s time matched the index snapshot than when the index came from the other year. That is evidence that swapping indexed content can influence answers in the studied system. For Alder, the analogous test fixes the model and question, switches the policy snapshot, and checks the resulting answer against the correct time for each snapshot.

## A citation lets you inspect the claim

Suppose the assistant says “15:30 on weekdays, according to A-2026-R2.” **Traceability** is the ability to connect the claim or output to the inputs used to produce it. A useful citation points to a versioned passage that the reader can open and check. When the policy is stale, a trace can tell the engineer whether search returned the old copy, the organizer left out the new copy, or the model misread what it received. [Section 5.3](QA-5.3-core-rag-modules.md) showed why preserving those boundaries matters.

There are two checks in a citation-bearing answer. The first is provenance: does that ID actually refer to a passage the model received? The second is support: does the passage justify the particular claim? An answer that cites the correct passage ID while saying “15:30 every day” still overstates a weekday-only policy. A source can also be faithfully quoted and outdated. Grounding reduces the need to guess from memory when the right evidence is available. Evaluate correctness, source applicability, and factual support independently.

## Make private evidence available to the right request

An external source can contain private material which the base model was never trained to answer from. That is useful only when the system retrieves on behalf of the right employee. Before the generator receives content, the application should verify the caller’s permissions and the requested scope. A service credential that can search every depot, discussed in [Section 2.1](QA-2.1-http-json-and-api-keys.md), is distinct from an employee’s right to view the results. Use the same authorization rules when displaying citations or returning from a cache. Treat private content sent to a model provider according to the organization’s data rules. Check what can be sent, stored, and logged for the specific deployment.

This is the bargain of external knowledge. Updating one policy can be cheaper and easier to review than updating model weights. The service now owns synchronization, access control, retention, and evidence quality. Without those properties the model may produce a confident answer supported by a document the user should never have seen, or by a version no one should use for today’s decision.

## Try it yourself

The service retrieves the new 15:30 policy for today's ticket. The final answer says 16:00 and cites the old ID. What would you check to isolate the cause?

**Solution.** Inspect the returned response ID and cache status first. If it was generated for this request, compare the retrieved and supplied source IDs. The organizer may have packed the wrong passage. If only the revised source was supplied, the old citation should fail membership validation. If it instead cites the new ID with the wrong time, verify whether the text supports the claim. That separates provenance from evidence use.

Fresh documents are a good reason to add retrieval. [Section 5.6](QA-5.6-choosing-rag-or-alternatives.md) examines cases where a different mechanism already has the data or better fits the task.

## Sources

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks, Section 4](https://arxiv.org/pdf/2005.11401#page=8), Lewis et al., 2020. Reports the experiment that switched Wikipedia index snapshots.
- [Enabling Large Language Models to Generate Text with Citations](https://aclanthology.org/2023.emnlp-main.398/), Gao et al., 2023. Evaluates generated answers and citation support as distinct properties.
- [RAG and Generative AI](https://learn.microsoft.com/en-us/azure/search/retrieval-augmented-generation-overview), Microsoft Learn. Discusses private search sources, filters, and grounding in application workflows.
- [Elasticsearch: Near real-time search](https://www.elastic.co/docs/manage-data/data-store/near-real-time-search). Explains why search visibility follows a refresh after indexing.

Verified on: 2026-12-17
