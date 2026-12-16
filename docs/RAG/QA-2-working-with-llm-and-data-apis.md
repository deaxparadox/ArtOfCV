# Chapter 2. Working with LLM and data APIs

Alder's support assistant knows how to answer from a depot policy. Now the backend has to fetch that policy, deliver it to the model, and handle failures between the employee's question and the verified reply. This chapter follows the same request into a service that can measure, validate, and reproduce its behavior.

The lessons use Python 3.13. Run each example from `docs/RAG/code` in the virtual environment created in [Section 1.1](QA-1.1-next-token-prediction.md). The HTTP example runs against a local server. The model and batch examples use fixtures, so no provider credentials are needed.

- [2.1 HTTP requests, JSON bodies, and API keys](QA-2.1-http-json-and-api-keys.md)
- [2.2 The lifecycle of a model request and its stream](QA-2.2-request-lifecycle-and-streaming.md)
- [2.3 Rate limits, timeouts, retries, and idempotency](QA-2.3-retries-timeouts-and-idempotency.md)
- [2.4 Counting tokens and budgeting the assembled input](QA-2.4-token-counting-and-budgeting.md)
- [2.5 Validate model outputs before the backend uses them](QA-2.5-validating-model-outputs.md)
- [2.6 Async requests, concurrency limits, and batch jobs](QA-2.6-async-batch-and-concurrency.md)
- [2.7 From a notebook to a repeatable script and service](QA-2.7-project-layout-and-versioning.md)
- [2.8 Reproducibility, request records, and replay](QA-2.8-reproducibility-and-replay.md)

[Back to the roadmap](README.md#chapter-2-working-with-llm-and-data-apis-language-agnostic-engineering-basics)
