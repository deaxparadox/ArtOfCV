import argparse
from time import perf_counter_ns

import faiss
import numpy as np


def recall_at_k(reference: np.ndarray, found: np.ndarray) -> float:
    matches = sum(
        len(set(exact) & set(approx))
        for exact, approx in zip(reference, found, strict=True)
    )
    return matches / reference.size


def main(show_timing: bool) -> None:
    faiss.omp_set_num_threads(1)
    rng = np.random.default_rng(10)
    base = rng.standard_normal((5000, 48), dtype=np.float32)
    queries = rng.standard_normal((96, 48), dtype=np.float32)
    faiss.normalize_L2(base)
    faiss.normalize_L2(queries)
    k = 10

    flat = faiss.IndexFlatIP(base.shape[1])
    flat.add(base)
    _, reference = flat.search(queries, k)
    assert recall_at_k(reference, reference) == 1.0
    print("Flat serialized bytes:", faiss.serialize_index(flat).nbytes)

    for links in (8, 16):
        graph = faiss.IndexHNSWFlat(base.shape[1], links, faiss.METRIC_INNER_PRODUCT)
        graph.hnsw.efConstruction = 80
        graph.add(base)
        print(f"M={links}, serialized bytes={faiss.serialize_index(graph).nbytes}")
        for effort in (10, 40, 100):
            graph.hnsw.efSearch = effort
            durations = []
            result = np.empty_like(reference)
            graph.search(queries[:1], k)
            for i in range(len(queries)):
                start = perf_counter_ns()
                _, ids = graph.search(queries[i:i + 1], k)
                durations.append(perf_counter_ns() - start)
                result[i] = ids[0]
            recall = recall_at_k(reference, result)
            print(f"  efSearch={effort:3}: recall@{k}={recall:.3f}")
            if show_timing:
                milliseconds = np.percentile(durations, 95) / 1_000_000
                print(f"    single-query p95: {milliseconds:.3f} ms")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--timing", action="store_true")
    main(cli.parse_args().timing)
