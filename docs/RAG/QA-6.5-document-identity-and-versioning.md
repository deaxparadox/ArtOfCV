# 6.5 Keep identity, versions, URLs, and timestamps separate

Alder moves the handbook to a new URL and publishes the 15:30 cutoff in the same week. The old URL redirects to the new location. A search result now links an old answer to today’s handbook, where the employee sees a different time. The service needs to distinguish the policy it meant, the revision it saw, where that revision came from, and when it applied.

## Name the object independently of its address

A **stable document ID** identifies the logical object across updates. When the source provides a persistent native object ID, use it together with the connector and organizational scope. Two wikis can both assign article 47 and mean different records. The same native object can move to a new folder or change its title. The logical ID can stay fixed as long as the source guarantees object continuity. If the source offers only URLs, define when redirects, moves, and aliases count as the same object. Persist that mapping rather than assuming similar paths or identical text establish identity. Treat the source URL as a locator. Keep an optional stable revision URL or an authorized archive reference when direct inspection of the original version matters.

A **version** identifies a particular revision of the document. Use the provider’s revision ID when it has the right semantics, and preserve provenance for the artifacts derived from it. A **content digest** identifies the supplied bytes for practical change detection. If the same URL yields new bytes, that can identify a new acquisition. If parsing rules change, the raw digest is the same while the derived text may change. Record the parser and cleaner version when comparing search artifacts. Access rules, effective dates, and source status can also change without a new body. Keep that metadata in the versioning and publishing model. The cleaned-text hash from [Section 6.4](QA-6.4-cleaning-and-deduplication.md) answers a different question about duplicate content.

```text
source object ID -> logical document
                          |
                          +--> revision r1 -> page or row
                          |
                          +--> revision r2 -> page or row
```

A citation should preserve the revision and the passage’s location, such as page 2 and a particular table row. If the live source link now resolves to r2, display that the original answer cited r1 and use a stable revision link when available. The same identity model helps later when a single document is split into several chunks. Each chunk should have enough lineage to identify the source revision and the extraction that produced it.

## Use the timestamp that answers the question

**Publication time** is when the owner released a revision. **Fetch time** is when the connector acquired it. **Effective time** is when the new rule starts governing decisions. Alder can publish the 15:30 rule at 09:00, the connector can fetch it at 09:12, and the change can start at 10:00. At 09:50, the old cutoff still applies. If the old copy is fetched again after r2, that later fetch does not make it current. Preserve offsets when parsing timestamps, compare instants in a consistent timezone, and distinguish the time governing a revision from the local clock time inside the policy itself. Do not silently treat a missing effective time as a source-defined date.

The fixture uses a **half-open interval** for applicability. Its start is included and its end is excluded. At the exact transition, r1 is outside its interval and r2 is inside its own. If two eligible revisions overlap unexpectedly, return a conflict to the caller or quarantine the inconsistent metadata instead of silently favoring the last download. If no interval applies, report the gap. Production policies may have exceptions, day types, territories, or explicit precedence rules that are not represented in this fixture.

## Construct the identity and then select the revision

Use Python 3.13. A **UUID**, or universally unique identifier, is a standard identifier format. A version 5 UUID deterministically derives an identifier from a namespace and name. Alder’s fixture builds the name from a JSON array ordered as tenant, connector, and native ID. That avoids ambiguity if one part contains a separator character. Given the same scope and native ID, the UUID stays fixed when the URL changes. The version key pairs the document ID with the source revision. `sha256` fingerprints the raw bytes. The fixture’s timestamp parser accepts ISO-format values that include a timezone offset such as `Z` for UTC. `applicable_at` compares the effective intervals, so the two times that control selection never depend on the fetch order.

Run [`ch6_5_document_identity_and_versioning.py`](code/ch6_5_document_identity_and_versioning.py) from `docs/RAG/code` with `.venv/bin/python -B ch6_5_document_identity_and_versioning.py`.

```python
import json
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from uuid import NAMESPACE_URL, UUID, uuid5


ALDER_NAMESPACE = uuid5(NAMESPACE_URL, "https://handbook.alder.example/ingestion")


def document_id(tenant: str, connector: str, native_id: str) -> UUID:
    name = json.dumps([tenant, connector, native_id], ensure_ascii=False, separators=(",", ":"))
    return uuid5(ALDER_NAMESPACE, name)


def instant(value: str) -> datetime:
    timestamp = datetime.fromisoformat(value)
    if timestamp.utcoffset() is None:
        raise ValueError("Timestamp must have a timezone offset")
    return timestamp


@dataclass(frozen=True)
class PolicyRevision:
    doc_id: UUID
    version: str
    source_url: str
    raw: bytes
    published_at: datetime
    fetched_at: datetime
    effective_from: datetime
    effective_until: datetime | None

    @property
    def version_key(self) -> tuple[UUID, str]:
        return self.doc_id, self.version

    @property
    def digest(self) -> str:
        return sha256(self.raw).hexdigest()


def applicable_at(
    revisions: list[PolicyRevision], doc_id: UUID, when: datetime
) -> PolicyRevision | None:
    eligible = [
        row for row in revisions
        if row.doc_id == doc_id
        and row.effective_from <= when
        and (row.effective_until is None or when < row.effective_until)
    ]
    if len(eligible) > 1:
        raise ValueError("Overlapping effective revisions")
    return eligible[0] if eligible else None


def main() -> None:
    doc_id = document_id("alder", "policy-wiki", "47")
    transition = instant("2026-12-17T10:00:00Z")
    old = PolicyRevision(
        doc_id, "r1", "https://handbook.alder.example/dispatch-old", b"cutoff 16:00",
        instant("2026-12-01T09:00:00Z"), instant("2026-12-17T11:00:00Z"),
        instant("2026-12-01T10:00:00Z"), transition,
    )
    new = PolicyRevision(
        document_id("alder", "policy-wiki", "47"),
        "r2", "https://handbook.alder.example/dispatch", b"cutoff 15:30",
        instant("2026-12-17T09:00:00Z"), instant("2026-12-17T09:12:00Z"),
        transition, None,
    )
    revisions = [old, new]
    assert old.doc_id == new.doc_id != document_id("alder", "ticketing", "47")
    assert old.version_key != new.version_key and old.digest != new.digest
    assert old.source_url != new.source_url and old.fetched_at > new.fetched_at
    before = applicable_at(revisions, doc_id, instant("2026-12-17T09:50:00Z"))
    at_change = applicable_at(revisions, doc_id, transition)
    assert before == old and at_change == new
    assert applicable_at(revisions, doc_id, instant("2026-11-30T12:00:00Z")) is None
    print("Same logical ID after move:", old.doc_id == new.doc_id)
    print("Same version and bytes:", old.version_key == new.version_key, old.digest == new.digest)
    print("Applicable at 09:50:", before.version, before.raw.decode())
    print("Applicable at 10:00:", at_change.version, at_change.raw.decode())


if __name__ == "__main__":
    main()
```

```text
Same logical ID after move: True
Same version and bytes: False False
Applicable at 09:50: r1 cutoff 16:00
Applicable at 10:00: r2 cutoff 15:30
```

The URL, bytes, publisher revision, and effective dates all change across the fixture, but the logical UUID stays the same. Treat IDs as lookup keys. Access control still decides whether a particular user may resolve an ID or follow a citation.

## Try it yourself

The parser is upgraded to retain the table heading. The PDF bytes, native object ID, and provider revision do not change. Which fields should stay fixed, and how does Alder avoid serving a mixture of old and new extracted chunks?

**Solution.** The logical ID, source revision, and raw digest stay fixed. The derived artifact records the new parser version. Rebuild the affected passages and publish a consistent new search snapshot, following [Section 5.8](QA-5.8-rag-workflow-phases.md). Keep provenance so it is possible to compare the two extracted representations against the same source.

The document now carries enough identity and scope to be published responsibly. [Section 6.6](QA-6.6-ingestion-quality-gates.md) decides what to do when those fields or required evidence are missing.

## Sources

- [PROV Data Model](https://www.w3.org/TR/prov-dm/), W3C Recommendation, 2013. Defines relationships among artifacts, derivations, and revisions.
- [RFC 9562: Universally Unique IDentifiers](https://www.rfc-editor.org/rfc/rfc9562.html#section-5.5), May 2024. Specifies deterministic name-based UUID version 5.
- [RFC 3339: Date and Time on the Internet](https://www.rfc-editor.org/rfc/rfc3339.html), July 2002. Describes interoperable date-time strings with timezone offsets.

Verified on: 2026-12-17
