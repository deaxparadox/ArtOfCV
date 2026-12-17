# 9.2 Decide who runs the encoder

Alder’s first corpus build runs overnight. The following morning, a dispatcher asks for the latest cutoff and expects an answer while a caller waits on the phone. Moving the embedding model to a hosted application programming interface, or **API**, can remove the need to manage inference machines. It introduces a network request into both jobs. Running open weights locally changes where the computation happens and who must keep it available.

## 9.2 Follow the text across the deployment boundary

With a hosted API the application prepares text and sends it to a provider, which runs the model and returns vectors. Both passages and live questions can contain sensitive text, even if the application stores only vectors afterward. Trace what the service receives and what its endpoint and account configuration allow it to retain. Check training use, abuse-monitoring logs, application state, and processing location separately. Apply the same questions to Alder’s own logs, traces, and backups. An answer about model training gives no answer about logging or retention.

With **open weights**, an available model checkpoint contains learned numerical parameters. Alder’s team can use a runtime to execute those weights on infrastructure it controls, subject to the checkpoint’s licence. The [MiniLM example](QA-4.2-from-counts-to-transformers.md) runs on a central processing unit using an ONNX model file. Production operation adds model loading, versioned artifacts, health checks, metrics, capacity and patching. Confirm how secrets, traffic, and logs move between components even when they are deployed in one network.

```text
approved text -> hosted endpoint -> vector -> tenant index
approved text -> local runtime   -> vector -> tenant index
```

In either case, the vector goes into the scoped index described in [Section 8.6](QA-8.6-namespaces-collections-and-multi-index-layouts.md). Treat derived embeddings as sensitive where appropriate, as discussed in [Section 4.10](QA-4.10-embedding-limits-and-privacy.md). Pin and record the model revision when the deployment supports it. Otherwise record the provider’s model identifier and watch for provider changes using a fixed set of test requests.

## 9.2 Compare the two queues Alder must serve

A hosted service can be quick to integrate, especially before the team knows how much capacity the corpus needs. Check peak requests, tokens per minute, model availability, and the time allowed for a rebuild. A provider limit can make a scheduled build compete with live questions, even while Alder’s own machines are idle. A self-hosted service can control that scheduling directly. It must provision enough workers at peak load and pay for reserved capacity even when it is idle. Measure both approaches using the same candidate quality requirements. If model quality differs, compare the cost of meeting the retrieval requirement, including changes to reranking or lexical search.

Suppose the hosted encoder becomes unavailable and the application has only vectors built by that encoder. Sending the query to an arbitrary local model can produce a correctly shaped vector with incompatible coordinates. A supervised fallback can serve lexical search or use a local encoder paired with a local index built for it. Decide what the user should see when the fallback has less coverage, and measure how long each path takes to recover. The compatibility failure is developed in [Section 9.8](QA-9.8-migrating-embedding-models.md).

## Try it yourself

Alder plans to embed the entire handbook with a hosted provider but keep live question encoding local so dispatcher text stays inside its network. What must be true for the design to work?

**Solution.** Local queries and hosted passages must use a compatible embedding space and the required query and passage preparation rules. This could work with verified compatible deployments of a model and pipeline. Two unrelated encoders of equal dimension give no such guarantee. A fully local paired index or a lexical path can support questions that cannot leave the network.

Once Alder knows where the computation runs, it still needs to prepare the two sides of the search. [Section 9.3](QA-9.3-query-vs-document-encoding.md) explains why the same words can need different formatting in each role.

## Sources

- [Data controls in the OpenAI platform](https://developers.openai.com/api/docs/guides/your-data), OpenAI. Separates model-training use, logging, application state, and retention controls.
- [Execution Providers](https://onnxruntime.ai/docs/execution-providers/), ONNX Runtime. Describes how a deployed runtime selects hardware execution backends.
- [Rate limits](https://developers.openai.com/api/docs/guides/rate-limits), OpenAI. Describes request and token limits as distinct controls.

Verified on: 2026-12-17
