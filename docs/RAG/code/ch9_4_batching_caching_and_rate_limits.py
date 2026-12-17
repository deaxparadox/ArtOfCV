from collections.abc import Iterator

Item = tuple[str, int]
Key = tuple[str, str, str, str]


class Throttled(Exception):
    pass


def batches(items: list[Item]) -> Iterator[list[Item]]:
    batch = []
    tokens = 0
    for item in items:
        text, length = item
        if not 1 <= length <= 6:
            raise ValueError(f"Input outside token budget: {text!r}")
        if len(batch) == 2 or tokens + length > 6:
            yield batch
            batch, tokens = [], 0
        batch.append(item)
        tokens += length
    if batch:
        yield batch


def embed_missing(
    items: list[Item], cache: dict[Key, int], service
) -> list[int]:
    keys = [
        ("alder", "fixture-r1", "passage-v1", text) for text, _ in items
    ]
    pending = {}
    for key, item in zip(keys, items, strict=True):
        if key not in cache:
            pending.setdefault(key, item)

    for batch in batches(list(pending.values())):
        texts = [text for text, _ in batch]
        try:
            outputs = service(texts)
        except Throttled:
            print("Throttled; retrying this batch once.")
            outputs = service(texts)
        if len(outputs) != len(texts):
            raise ValueError("Incomplete batch response")
        for text, output in zip(texts, outputs, strict=True):
            cache["alder", "fixture-r1", "passage-v1", text] = output

    return [cache[key] for key in keys]


class FakeService:
    calls = 0

    def __call__(self, texts: list[str]) -> list[int]:
        self.calls += 1
        print(f"Request {self.calls}: {texts}")
        if self.calls == 1:
            raise Throttled
        return [len(text) for text in texts]


if __name__ == "__main__":
    rows = [("Weekday cutoff", 3), ("Holiday cutoff", 3),
            ("Printer reset procedure", 4), ("Weekday cutoff", 3)]
    service = FakeService()
    cache: dict[Key, int] = {}
    first = embed_missing(rows, cache, service)
    replay = embed_missing(rows, cache, service)
    assert first == replay == [14, 14, 23, 14]
    assert service.calls == 3 and len(cache) == 3
    print("Output in original order:", replay)
    print("Total requests after replay:", service.calls)
