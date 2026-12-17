# 4.7 Embedding dimensions, truncation, and quantization

Alder plans to embed a million policy passages and keep several copies of the index during deployments. Each passage in the MiniLM example uses 384 coordinates. The engineer considers keeping fewer coordinates or storing each one with fewer bits. Both choices reduce storage, but one removes information by position and the other rounds the values that remain.

## Reduce the number of coordinates

**Dimensionality** is the number of coordinates in one embedding. A million vectors with 384 coordinates stored as 32-bit floating-point values occupy `1,000,000 × 384 × 4` bytes, or 1.536 GB in decimal units. This is the raw vector payload. Document IDs, metadata, index structures, extra copies, and service overhead add to the footprint. Reducing both query and document vectors to 128 coordinates lowers that payload by a factor of three. This can also reduce comparison work, although actual latency depends on the index and hardware.

A model’s coordinate order need not put the most useful information first. In the fixture below, the query is `(1, 0, 1)`, the weekday policy is `(0.7, 0.2, 1)`, and a holiday distractor is `(1, 0, 0)`. The full cosine score favors the weekday policy. If Alder drops the third coordinate, the holiday vector becomes perfectly aligned with the query. The removed coordinate carried a distinction the new score cannot see.

**Matryoshka representation learning** trains several prefixes of the same embedding to work at shorter and longer sizes. The name refers to nested Russian dolls. The training objective applies to selected prefixes as well as the full vector, giving the model a reason to put useful information in the early coordinates. Follow the encoder’s documented supported lengths, and evaluate each on the intended task. Training useful prefixes does not guarantee that rankings will match across lengths. For cosine search, normalize the chosen prefix for a unit-vector dot product, since an initial slice of a unit vector can have length less than one. The example uses cosine, which normalizes both operands when it scores. The pinned MiniLM encoder from [Section 4.2](QA-4.2-from-counts-to-transformers.md) is used elsewhere at full length. This experiment does not assume that it was trained with a Matryoshka objective.

## Keep dimensions and reduce numeric precision

**Quantization** represents values using a smaller set of available codes. **Scalar quantization** transforms each coordinate individually. With a simple symmetric 8-bit scheme and a step of 0.01, 0.501 and 0.502 both round to the integer code 50. Reconstructing either coordinate gives 0.50. This creates a tie where the float scores could distinguish the candidates. Values beyond the representable range are **clipped**, meaning they are replaced by the nearest endpoint. A narrow range gives finer resolution within that range and clips more outliers. A wide range preserves outliers but spreads the available codes farther apart. Real implementations can calibrate ranges using representative embeddings and can use different scales by dimension.

At 384 signed 8-bit values per vector, the raw payload for a million vectors is about 0.384 GB before scale or index overhead. At 128 coordinates and 8 bits it is about 0.128 GB. Quantizing a model’s *weights* serves a different purpose from quantizing the *vectors it outputs*. Alder can keep a full-precision encoder, quantize documents for the shortlist, and then rescore the shortlist using stored or reconstructed higher-precision data when available. As in [Section 4.4](QA-4.4-bi-encoders-and-cross-encoders.md), the second stage can improve an ordering only if the applicable passage made the shortlist.

## Inspect the two changes separately

Use Python 3.13 and the cosine and dot helpers from [Section 4.3](QA-4.3-similarity-measures.md). In the prefix experiment, the cosine helper sees either all three or just two coordinates. The same passage scores differently because the angle is calculated in a different space. In the scalar experiment, `quantize` divides by a common step, rounds, then clamps to the symmetric integer range −127 through 127. The Python tuples demonstrate the codes. They are not packed one byte per element. `dequantize` multiplies each code by the step so we can compare approximate scores with the originals.

Run [`ch4_7_dimensions_and_quantization.py`](code/ch4_7_dimensions_and_quantization.py) from `docs/RAG/code` with `.venv/bin/python -B ch4_7_dimensions_and_quantization.py`.

```python
from ch4_3_similarity_measures import cosine, dot


def quantize(vector: tuple[float, ...], step: float) -> tuple[int, ...]:
    if step <= 0:
        raise ValueError("Quantization step must be positive")
    return tuple(max(-127, min(127, round(value / step))) for value in vector)


def dequantize(codes: tuple[int, ...], step: float) -> tuple[float, ...]:
    return tuple(code * step for code in codes)


def main() -> None:
    query = (1.0, 0.0, 1.0)
    weekday = (0.7, 0.2, 1.0)
    holiday = (1.0, 0.0, 0.0)
    full = (cosine(query, weekday), cosine(query, holiday))
    prefix = (cosine(query[:2], weekday[:2]), cosine(query[:2], holiday[:2]))
    assert full[0] > full[1]
    assert prefix[0] < prefix[1]

    step = 0.01
    first, second = (0.502, 0.0), (0.501, 0.0)
    first_codes = quantize(first, step)
    second_codes = quantize(second, step)
    assert dot((1.0, 0.0), first) > dot((1.0, 0.0), second)
    assert first_codes == second_codes == (50, 0)
    assert dequantize(first_codes, step) == (0.5, 0.0)
    assert quantize((-3.0, 3.0), step) == (-127, 127)

    print(f"Full cosine: weekday={full[0]:.3f}, holiday={full[1]:.3f}")
    print(f"Prefix cosine: weekday={prefix[0]:.3f}, holiday={prefix[1]:.3f}")
    print(f"Quantized codes: {first_codes} and {second_codes}")


if __name__ == "__main__":
    main()
```

```text
Full cosine: weekday=0.972, holiday=0.707
Prefix cosine: weekday=0.962, holiday=1.000
Quantized codes: (50, 0) and (50, 0)
```

When choosing a storage format, vary one setting at a time. Compare retrieval against full-precision vectors and against labeled evidence at the actual result depth. A small coordinate-wise error may leave most rankings intact and still swap neighboring scores near the cutoff. Report the model revision, dimension, normalization, and encoding policy together so new vectors are compatible with the stored index.

## Try it yourself

Alder truncates only the query to 128 coordinates and compares it with 384-coordinate stored vectors. The client offers to silently compare only pairs of coordinates it can zip. What should the team change?

**Solution.** Use the same defined prefix and scoring convention for both query and documents. Configure the index for the chosen dimension, normalize the prefix where required, and check quality before switching. A silent partial comparison hides the mismatch and may differ from the index’s documented scoring.

The coordinate space also defines which inputs can be compared at all. [Section 4.8](QA-4.8-multilingual-and-multimodal.md) considers queries and passages that arrive in different languages or media.

## Sources

- [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147), Kusupati et al., 2022. Describes learning useful prefixes at several embedding dimensions.
- [Sentence Transformers: Embedding Quantization](https://www.sbert.net/examples/sentence_transformer/applications/embedding-quantization/README.html). Explains scalar quantization, calibration ranges, and retrieval with reduced-precision embeddings.
- [Faiss: MetricType and distances](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances). Explains normalization before dot-product search to obtain cosine rankings.

Verified on: 2026-12-16
