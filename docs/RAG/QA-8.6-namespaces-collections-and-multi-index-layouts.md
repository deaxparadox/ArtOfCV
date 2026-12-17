# 8.6 Choose namespaces, collections, and index layouts

Alder opens the dispatch assistant to Birch. Each company uses the nickname “Depot A,” and each uploads a handbook with a section called `weekday`. The support experience stays almost the same, but the service now answers on behalf of two separate customers. Each customer is a **tenant**, an organization with its own data and access rules. A support request needs a trustworthy decision about where to search before its text can determine what to retrieve.

## 8.6 Choose the boundary that matches how people search

All the records can share one index, with tenant as a required filter. This fits a workload whose tenants use the same field types, ranking settings, and retention rules. It also makes an omitted tenant predicate especially consequential. Treat tenant as trusted request context and use the same scope for search, citations, updates, and deletion. For queries that span tenants, require separately authorized scopes. An application role that may search Alder cannot gain Birch access by naming Birch in its query text.

A **namespace** is a named partition within a service’s storage or query hierarchy. In Pinecone’s documented serverless design, an index declares settings such as vector dimensions and similarity metric, and searches target a specific namespace. One namespace per tenant gives the service a natural place to send a tenant-scoped operation or remove a tenant’s searchable records. Inside Alder’s namespace, an employee still needs group permissions to read a supervisor briefing. The namespace can constrain the target of a query after the application has selected it from authenticated context.

A **collection** commonly groups records with compatible search configuration, though providers give the term different meanings. Qdrant documents placing many tenants in one collection and separating them with tenant fields or storage shards. A **shard** is a partition of a larger data store that can be placed or managed separately. A single collection can also mix shared partitions for small tenants with dedicated ones for larger tenants. Compare the provider’s actual query routing, privileges, backups, and failure behavior. A collection name alone gives little information about credential scope or placement.

| Layout | A reason to choose it | Work it introduces |
| --- | --- | --- |
| Shared index with tenant filters | Similar settings for many tenants and occasional explicitly authorized cross-tenant searches | Enforce scope on every path and measure how selective filters affect retrieval. |
| Common index with tenant namespaces | Most requests target exactly one tenant, and each tenant’s searchable data has its own lifecycle | Resolve namespaces from verified context and explicitly coordinate cross-tenant requests. |
| Separate indexes or collections | Workloads require different schemas, rebuild schedules, credentials, or operational boundaries that the provider can enforce | Provision, observe, and migrate more targets. A tenant per index can create substantial overhead. |

## 8.6 Route one request across two search indexes

Alder keeps a lexical index that finds matching terms such as printer error codes and a vector index that compares numeric representations of queries and passages. The two stores organize the same evidence differently. The release record points to the agreed pair of build targets from [Section 8.5](QA-8.5-updates-and-deletes.md). A request first resolves the tenant and authorized groups. It reads the active pair once, uses tenant-scoped targets on both paths, and then merges results by the agreed chunk identity.

```text
verified Alder session -> active search release 12
  |-> lexical build 29, Alder -+
  |-> vector build 41, Alder --+-> merge by chunk identity
                                       |
                                       v
                                 authorize and cite
```

Suppose the lexical index finds chunk `alder/handbook/r2/weekday` at position 1 while the vector index finds the same chunk at position 3. The merged list should contain one piece of evidence with one lineage. The two numeric scores may be on different scales. A simple **rank fusion** rule, meaning a rule that combines positions, can add `1 / position` from each list. This example gives the common result `1 + 1/3` and a record that appears only at position 2 gets `1/2`. These are illustrative values. Evaluate a fusion rule before using it, because its weights can favor results that appear in both lists even when an exact error-code hit deserves priority. Both retrieval paths must check eligibility before they contribute evidence. A union that admits one stale or incorrectly scoped list can expose whatever that path returned.

A separate index is also useful while migrating a vector representation. Rebuild the new index while the old version serves reads, compare results against known questions, and switch the target only once the new build is ready. Elasticsearch, for example, documents aliases as stable names that can change backing indexes, including multiple actions in a single atomic operation. An Elasticsearch alias change governs its own targets. A coordinator still needs to align it with another store and handle what an in-flight request can see.

## Try it yourself

Alder and Birch authorize a joint search over carrier schedules. Their private dispatch policies remain private. How would you route the joint search and stop a collision between their two `weekday` section names?

**Solution.** Derive the permitted scopes from the current joint agreement and caller, then query only the shared carrier-schedule targets or apply that intersection as a mandatory filter on each eligible path. Merge using a scoped, revision-specific chunk key. A shared artifact can be represented once if it has an explicit shared identity and access rule. Matching section names alone cannot establish either condition.

The choice of index layout determines where a search runs and which records can participate. [Chapter 9](QA-9-embedding-models-in-practice.md) turns to what the vector path stores and how to choose a model for Alder’s questions.

## Sources

- [Implement multitenancy](https://docs.pinecone.io/guides/data/implement-multitenancy#how-it-works), Pinecone. Describes index-wide settings and namespace-scoped operations.
- [Multitenancy](https://qdrant.tech/documentation/manage-data/multitenancy/), Qdrant. Explains shared collections, tenant filtering, and shard-based isolation.
- [Aliases](https://www.elastic.co/docs/manage-data/data-store/aliases), Elastic. Documents stable names and atomic batches of alias actions.

Verified on: 2026-12-17
