from ch3_1_retrieval_problem import CORPUS
from ch3_3_inverted_index import build_index, posting_ids


def precision_recall(
    returned: set[str], relevant: set[str]
) -> tuple[float | None, float | None]:
    hits = len(returned & relevant)
    precision = hits / len(returned) if returned else None
    recall = hits / len(relevant) if relevant else None
    return precision, recall


def show(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.3f}"


def main() -> None:
    index, _ = build_index(CORPUS)
    code_ids = set(posting_ids(index, "e-4021"))
    offline_ids = set(posting_ids(index, "offline"))
    printer_ids = set(posting_ids(index, "printer"))
    relevant = {"PRINT-4021", "PRINT-4021-CHECK"}
    cases = [
        ("Code AND offline", code_ids & offline_ids, (1.0, 0.5)),
        ("Code only", code_ids, (1.0, 1.0)),
        ("Code OR printer", code_ids | printer_ids, (2 / 3, 1.0)),
        ("No hits", set(), (None, 0.0)),
    ]
    for name, returned, expected in cases:
        precision, recall = precision_recall(returned, relevant)
        assert (precision, recall) == expected
        print(f"{name}: precision={show(precision)}, recall={show(recall)}")

    assert precision_recall({"PRINT-4022"}, set()) == (0.0, None)
    assert precision_recall(set(), set()) == (None, None)


if __name__ == "__main__":
    main()
