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
