def simulate(requests: list[list[str]], mark: str) -> list[str]:
    """Say for each request whether its marked prefix was already stored."""
    stored: set[str] = set()
    outcomes = []
    for blocks in requests:
        prefix = "".join(blocks[:blocks.index(mark) + 1])
        outcomes.append("read" if prefix in stored else "write")
        stored.add(prefix)
    return outcomes

if __name__ == "__main__":
    chunks = ["chunk 1", "chunk 2", "chunk 3"]
    layouts = {
        "document first": [["DOC", c] for c in chunks],
        "chunk first": [[c, "DOC"] for c in chunks],
        "clock first": [[f"10:00:0{i}", "DOC", c]
                        for i, c in enumerate(chunks)],
    }
    for label, requests in layouts.items():
        print(f"{label:15}{simulate(requests, 'DOC')}")

def document_cost(calls: int, read_rate: float = 0.05) -> float:
    return 1.25 + (calls - 1) * read_rate


if __name__ == "__main__":
    for calls in (1, 2, 10):
        print(f"{calls:2} chunks: without cache {calls:5.2f}, "
              f"with {document_cost(calls):5.2f}")

PRICES = {  # input, cache write, cache read, output
    "claude-opus-5-6": (4.00, 5.00, 0.20, 20.00),
    "claude-haiku-5-5": (0.10, 0.125, 0.01, 0.50),
}
DOC, CHUNK, ASK, OUT = 8000, 800, 50, 100  # tokens


def cost(model: str, cached: bool) -> float:
    """Dollars to write contexts for one million tokens of documents."""
    full, write, read, output = PRICES[model]
    documents = 1_000_000 / DOC
    calls = documents * (DOC / CHUNK)
    total = calls * (CHUNK + ASK) * full + calls * OUT * output
    if cached:
        total += documents * DOC * write + (calls - documents) * DOC * read
    else:
        total += calls * DOC * full
    return total / 1_000_000


if __name__ == "__main__":
    for model in PRICES:
        print(f"{model:17} no cache ${cost(model, False):6.2f}   "
              f"cached ${cost(model, True):6.2f}")

from concurrent.futures import ThreadPoolExecutor


def build(document: str, chunks: list[str], generate) -> list[str]:
    if not chunks:
        return []
    first = generate(document, chunks[0])  # writes the cache
    with ThreadPoolExecutor(max_workers=4) as pool:
        rest = pool.map(lambda c: generate(document, c), chunks[1:])
        return [first, *rest]


if __name__ == "__main__":
    log = []

    def generate(document, chunk):
        log.append(f"start {chunk}")
        log.append(f"end {chunk}")
        return chunk.upper()

    print(build("doc", ["a", "b", "c"], generate))
    print(log[:2])

from types import SimpleNamespace


def cache_status(usage) -> str:
    if usage.cache_read_input_tokens:
        return "read"
    if usage.cache_creation_input_tokens:
        return "wrote"
    return "not cached"


if __name__ == "__main__":
    for written, read in ((8000, 0), (0, 8000), (0, 0)):
        usage = SimpleNamespace(cache_creation_input_tokens=written,
                                cache_read_input_tokens=read)
        print(cache_status(usage))
