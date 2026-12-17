# 6.1 Which sources can answer the question?

Alder’s support desk tests its new handbook assistant with a question about Depot A’s 15:30 weekday cutoff. The signed policy is in a PDF. The wiki says 16:00, a ticket quotes an exception for one order, and the dispatch API reports whether a particular order has already left. All four sources are relevant to shipping. Only some can support a given claim. Ingestion starts by deciding which ones belong in the corpus and what each one is allowed to establish.

## Choose a source for the fact, then choose a parser for the format

An **authoritative source** is the record the organization relies on for a particular fact. Authority depends on the question. The approved handbook governs the general cutoff, while the order system records what happened to a specific order. An internal ticket can explain why an exception was approved for one customer. Treating that text as a rule for everyone loses its scope. Record authority, effective date, owner, and access permissions when choosing sources. An easy format or a familiar keyword gives no reason to give a source precedence over a signed policy.

**Ingestion** brings source material into a form the retrieval system can prepare for search. It starts with acquisition, then includes parsing, cleaning, document identity, and quality checks. The source type determines what counts as a record. The parser extracts content from the format. An **Office** file might be a word-processing document, spreadsheet, or slide deck. A ticket and a wiki article could both be delivered as JSON from an API, yet the wiki has page revisions while a ticket has comments and attachments. Preserve the structure that helps later stages interpret and cite the text.

| Source Alder could add | Unit to capture and what to preserve |
|---|---|
| Policy PDFs | File revision, page, section, table headings, and edition. A scanned page may contain only an image. |
| HTML web pages and wikis | Main article, stable page ID and revision when available, section headings, and a source link. Menus and templates can recur on every page. |
| Word, spreadsheet, and presentation files | Heading hierarchy, sheet and table labels, slide numbers, and relevant notes. A value such as “15:30” needs its row or column label. |
| Tickets, chat logs, and email | Thread and message IDs, authorship, timestamps, attachments, and conversation scope. A quoted reply can duplicate earlier content. |
| Code repositories | Repository, revision, path, and relevant symbol or line range. Filter generated output and keep branch and access context. |
| Databases and APIs | Stable row or object IDs, selected fields, update semantics, and permissions. Use a live authorized read for facts that must reflect current state. |
| Audio or video transcripts | Media ID, timestamp ranges, language, and speaker labels when available. A transcript can omit a diagram, panel code, or an important non-speech sound. |

## Draw the boundary for the first corpus

Start with the set of facts the assistant needs to support. For Alder’s first release, that means the signed policy for general cutoffs and the carrier bulletin for its explicitly defined exceptions. Use the order API at request time for last-known shipment status, following the distinction in [Section 5.6](QA-5.6-choosing-rag-or-alternatives.md). A wiki may eventually help with workflow explanations. Keep that intent separate from policy authority, and prevent the wiki’s older cutoff from overriding the handbook. Restrict tickets, chat, and email to a reviewed need and authorized audience before selecting them at all. Their apparent usefulness does not make them appropriate for a broadly searchable collection.

Walk the same ticket from its origin. The source manifest records that the handbook PDF governs the depot cutoff. Inside it, the policy is a row from a table scoped to Depot A and weekdays. The **provenance** of that row is the source and version from which it came, plus its location within the PDF. When the model explains the cutoff, the employee should be able to open or identify that row later. Keep enough information to do that even after the next policy edition replaces the current one. The stable ID and versioning details come in [Section 6.5](QA-6.5-document-identity-and-versioning.md).

A source’s credentials and ownership are part of the design. The service account that reads a wiki may have access to more pages than a particular user. Ingestion must capture the permissions needed by retrieval, or keep a source out of the searchable collection until a defensible rule exists. Connectors should also distinguish which systems to poll for changes and which have reliable deletion signals. Those concerns determine the sync method in [Section 6.2](QA-6.2-connectors-and-sync.md).

## Try it yourself

A support ticket says, “Today only, Depot A can accept this urgent order at 16:00.” The approved weekday handbook says 15:30. Which source would you use to answer “What is the general weekday cutoff?” What changes if the question asks about the exact urgent order?

**Solution.** Use the approved handbook for the general rule. For the specific order, check the authorized order record or exception register for the customer, date, and approval. The support ticket can be a useful lead if the employee may access it. A one-off exception needs its own scope before it can support an answer.

## Sources

- [Azure Blob Indexer](https://learn.microsoft.com/en-us/azure/search/search-how-to-index-azure-blob-storage), Microsoft Learn. Lists supported file formats and parsing modes and discusses source context and permissions.
- [Extract and enrich SharePoint documents](https://learn.microsoft.com/en-us/azure/search/search-how-to-use-content-understanding-sharepoint), Microsoft Learn. Describes document extraction and preserving structure across several Office formats.
- [PROV Data Model](https://www.w3.org/TR/prov-dm/), W3C Recommendation, 2013. Defines provenance and derivation relationships.

Verified on: 2026-12-17
