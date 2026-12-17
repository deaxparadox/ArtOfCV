# 8.1 Store enough information to use a chunk again

An Alder dispatcher asks when Depot A stops accepting weekday orders. Search returns “Weekday orders close at 15:30.” The sentence looks useful. The dispatcher still needs to know which depot it applies to, whether the rule is in force today, and where to check it. If an employee from another company runs the same search, the passage might need to stay entirely out of their results. All three decisions depend on facts that the sentence alone cannot supply.

In [Section 7.4](QA-7.4-lost-chunk-context.md) we carried a heading into retrieval so the passage could be found under the right scope. Here we also store scope as **metadata**, named values that code can compare or display. The **schema** defines the field names, their meanings, and the constraints imposed on them. A human can read a heading like “Depot A / Weekdays” while an application can enforce `depot_id == "depot-a"` even if a later editor renames that heading.

## 8.1 From a passage to a record

| Store | What it lets Alder do |
| --- | --- |
| Evidence text, optionally alongside separate retrieval text | Quote the original wording and find the passage using the context added in [Section 7.5](QA-7.5-chunk-enrichment.md). |
| Document ID, source locator, revision ID | Tell the handbook apart from a carrier notice and locate the exact version. See [Section 6.5](QA-6.5-document-identity-and-versioning.md). |
| Section ID and an applicable locator | Jump to a PDF page and row, a wiki anchor, or a transcript time range. Store the kind of locator with its value. |
| Author or owning team and document type | Credit the source and distinguish a policy owned by Dispatch Operations from an informal discussion. |
| Publication time and effective interval | Answer “when was this released?” and “when did the rule apply?” independently. |
| Language, depot, and other policy scope | Find the appropriate translation or apply a requirement such as Depot A. |
| Tenant and access rules or a reference to them | Decide which organization and which authenticated users may see the record. |

Decide what a missing value means before accepting records. A wiki section can lack a PDF page by design. A PDF citation to page zero should fail if the system uses one-based page numbers. An absent language can mean unknown, while an absent permission record should make the passage ineligible until the service resolves its access. An empty set of groups has a separate meaning in a policy that supports explicit public access. Represent that public state explicitly.

Consider what happens when Alder publishes r2 at 09:00 and makes it effective at 10:00 on the same day, with times recorded here in UTC, Coordinated Universal Time. At 09:50, taking the most recently published row would return 15:30 too early. Compare the requested instant with the **effective interval** instead, including the start and excluding the end. Keep the time printed inside the rule in its policy timezone. A local cutoff of 15:30 is a different kind of value from an effective instant stored in UTC.

When preparing the search record, the ingestion worker may copy fields such as depot and language from the source catalog. This saves a lookup during retrieval. It also means a depot correction can leave an out-of-date search copy. Decide which component owns each field and when copies are refreshed. In particular, if security metadata is copied, the system needs current authorization at the boundary where results become visible to a caller or leave for a model.

## Try it yourself

A new wiki revision preserves the sentence, changes its heading, and removes access for the carrier group. Which parts of the record need attention even if the body digest matches the previous revision?

**Solution.** Update or reconcile the revision and section locator, refresh any retrieval text that uses the heading, and enforce the new access rule. A matching body digest says the bytes under comparison stayed the same. It conveys no information about who may read them or where a reader can find them.

A row can hold all these fields, but a search hit still needs a reliable route to its parent. [Section 8.2](QA-8.2-chunk-lineage.md) builds that route and tests what happens when a chunk points to the wrong revision.

## Sources

- [CREATE TABLE](https://www.sqlite.org/lang_createtable.html), SQLite. Documents column definitions and constraints, including nullability and checks.
- [Query DSL overview: Query and filter context](https://www.elastic.co/docs/explore-analyze/query-filter/languages/querydsl#query-filter-context), Elastic. Shows exact and date-range conditions on structured fields.
- [Chunk and vectorize with the Document Layout skill](https://learn.microsoft.com/en-us/azure/search/search-how-to-semantic-chunking), Microsoft Learn. Describes extracting headings and structural context for passages.

Verified on: 2026-12-17
