# 7.3 How size and overlap change what can be retrieved

The team tries equally sized chunks on a cleaned handbook export. One chunk ends at “Depot A,” and the next begins with “weekday cutoff 15:30.” The words are all searchable, but answering from either result alone would require the model to supply a missing detail. Altering the boundary changes whether there is an answer-bearing item to retrieve in the first place.

## Move the window without losing the evidence

A **window** is a contiguous sequence of input units. Its width is the maximum number of units it holds. **Overlap** is the number of units shared between consecutive full windows. The **stride** is how far the start moves on each step. For width `w` and overlap `o`, stride is `w - o`. The window needs positive width and the overlap must be shorter than the window, otherwise advancing can get stuck. Use the same coordinate system throughout. The code below uses positions in a small word list. Real input limits use the target tokenizer’s token counts.

Alder’s relevant evidence is the five units at positions 4 through 8, inclusive: “Depot A weekday cutoff 15:30.” With six-unit windows and no overlap, the first covers positions 0 through 5 and the second begins at 6. Neither carries the whole fact. With two units of overlap, the second begins at 4 and ends before 10. That window includes the full evidence phrase. The last window stops at the end of the sequence. The overlap fixes this alignment; a longer clause or different boundary can still need a better unit.

```text
evidence:                  [4 5 6 7 8]
no overlap:      [0 1 2 3 4 5] [6 7 8 9 10]
overlap of 2:    [0 1 2 3 4 5]
                         [4 5 6 7 8 9]
                                 [8 9 10]
```

For a positive document length `N` no larger than `w`, one window is enough. When `N > w`, the last start must advance far enough for its right edge to reach `N`. That requires `ceil((N - w) / (w - o))` advances, plus the first window. Here `ceil` rounds up. This count assumes a final possibly short window and no extra tail once a window reaches the end. It helps estimate ingestion work and the number of embedded vectors for a corpus with known document lengths. Every repeated unit may also consume input budget when several neighboring chunks reach the model.

## Trace the cost of the improved boundary

The local Python 3.13 example walks eleven units with two configurations. `windows` records half-open bounds `[start, end)`, meaning the endpoint is excluded. After appending a span it stops once the right edge reaches the input length. `covers` checks whether a candidate has both edges of the required evidence. `indexed_units` sums the lengths of all windows. The difference between that sum and the input length counts repeated units in this fully covered example.

Run [`ch7_3_chunk_size_and_overlap.py`](code/ch7_3_chunk_size_and_overlap.py) from `docs/RAG/code` with `.venv/bin/python -B ch7_3_chunk_size_and_overlap.py`.

```python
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
```

```text
Overlap 0: [(0, 6), (6, 11)], full evidence=False, units=11
Overlap 2: [(0, 6), (4, 10), (8, 11)], full evidence=True, units=15
```

The useful overlap adds four repeated units to this small index. In a real system it can increase embedding work and storage, and nearly identical matches can occupy several top-k slots that could have covered different topics. Larger chunks also bring more surrounding terms or vector features into each candidate, so unrelated details can influence scoring or crowd the prompt. Shorter chunks can make lookup terms easier to match and still force the system to retrieve several fragments to support one answer.

Choose sizes according to source structure, task and encoder. Questions about one error code can be supported by a small section or row. Questions about exceptions may require a linked parent or several passages. Confirm the nominal chunk plus title and contextual text fits the actual embedding model, and measure the generator-side packing separately. Changing the encoder can change token counts, truncation behavior, and which size ranks best. [Section 7.7](QA-7.7-measuring-chunking-quality.md) measures evidence and budget together.

## Try it yourself

The parts that mention the weekday time and the legal exception are twenty source units apart. Increasing overlap does not make the six-unit window longer. What could retrieve them together?

**Solution.** Retrieve multiple source spans or expand a small hit to a parent section with enough evidence, subject to relevance, access, and prompt budget. Another option is to index a structure-aware rule unit if the source provides a coherent block. Overlap changes which windows are sampled, not the amount of material one window can contain.

Keeping the two halves of a clause together helps only if they contain the context that makes the clause apply. [Section 7.4](QA-7.4-lost-chunk-context.md) examines the heading and revision details that can still go missing.

## Sources

- [Evaluating Chunking Strategies for Retrieval](https://www.trychroma.com/research/evaluating-chunking), Chroma, 2024. Evaluates overlap and chunk sizes using token-level retrieval measures.
- [Dense X Retrieval](https://arxiv.org/abs/2312.06648), Chen et al., 2024. Compares retrieval units of different granularities.
- [all-MiniLM-L6-v2 model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md). Provides a model-specific example of truncation behavior.

Verified on: 2026-12-17
