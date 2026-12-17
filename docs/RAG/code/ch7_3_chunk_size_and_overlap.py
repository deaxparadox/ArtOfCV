def windows(length: int, width: int, overlap: int) -> list[tuple[int, int]]:
    if length < 0 or width <= 0 or not 0 <= overlap < width:
        raise ValueError("Require length >= 0 and 0 <= overlap < width")
    stride = width - overlap
    bounds = []
    for start in range(0, length, stride):
        end = min(start + width, length)
        bounds.append((start, end))
        if end == length:
            break
    return bounds


def covers(window: tuple[int, int], evidence: tuple[int, int]) -> bool:
    return window[0] <= evidence[0] and evidence[1] <= window[1]


def main() -> None:
    units = "Carrier staff confirm loading Depot A weekday cutoff 15:30 local time".split()
    evidence = (4, 9)
    assert units[evidence[0]:evidence[1]] == "Depot A weekday cutoff 15:30".split()
    for overlap, expected in [(0, False), (2, True)]:
        bounds = windows(len(units), 6, overlap)
        covered = any(covers(window, evidence) for window in bounds)
        indexed_units = sum(end - start for start, end in bounds)
        assert covered == expected
        assert indexed_units - len(units) == (4 if overlap else 0)
        print(f"Overlap {overlap}: {bounds}, full evidence={covered}, units={indexed_units}")
    assert windows(0, 6, 2) == []
    assert windows(4, 6, 2) == [(0, 4)]


if __name__ == "__main__":
    main()
