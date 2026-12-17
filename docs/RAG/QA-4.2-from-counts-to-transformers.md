# 4.2 From count vectors to transformer passage embeddings

The engineer in [Section 4.1](QA-4.1-meaning-as-geometry.md) could draw sensible positions for three pieces of text. Alder has thousands of pages and new support questions every day. We need a repeatable way to assign coordinates to each text, including paraphrases the engineer never wrote down.

## Keep one coordinate per term, then change what a coordinate represents

A **count vector** assigns one coordinate to each term in a fixed vocabulary. The value is the term’s count in the text. With the vocabulary `[dispatch, cutoff, printer]`, “dispatch cutoff” becomes `[1, 1, 0]`, while “printer” becomes `[0, 0, 1]`. The index from [Section 3.3](QA-3.3-inverted-index.md) held precisely the nonzero counts, organized by term for search. [Section 3.4](QA-3.4-boolean-and-tf-idf.md) then weighted those counts according to how common each term was. Count vectors provide a direct connection between a match and the words that produced it. They have no built-in way to treat “last order for same-day departure” and “dispatch cutoff” as related when their counted terms do not overlap.

Early **word embeddings** learned one vector per vocabulary item from its usage. For example, word2vec learned representations by predicting a word from nearby words or predicting nearby words from a word, depending on the variant. Words that occur in similar contexts can develop similar vectors without sharing letters. But an ordinary static word embedding gives the same “jam” vector in “printer jam” and “traffic jam.” Averaging static vectors yields one representation per sentence, while losing their order. “Switch A before B” and “switch B before A” have the same average when all their word counts are the same.

## Represent a word in context, then represent the passage

A **transformer** builds a contextual representation for each token. Its **attention** mechanism lets a position combine information from other positions according to learned weights. Position information helps the encoder distinguish word order. The output at “jam” can differ depending on whether “printer” or “traffic” appears nearby. A **token representation** is the resulting vector at one input position. To compare whole passages efficiently, an encoder can combine the sequence of token vectors into one passage vector. This operation is called **pooling**. Common choices include taking a special token's vector, averaging vectors, or using another learned pooling function. Follow the specific model’s recipe. Swapping pooling methods can change the geometry and invalidate comparisons with previously stored embeddings.

The released `all-MiniLM-L6-v2` checkpoint produces 384-dimensional sentence or short-paragraph embeddings. Its documented recipe includes **masked mean pooling** followed by length normalization. The mask marks genuine sequence positions with 1 and padding positions with 0. For a simplified sequence with token vectors `(2, 1)`, `(0, 3)`, and one padded vector, multiply by the per-position mask first, sum the remaining vectors, then divide by 2. The output is `(1, 2)`. Dividing by the padded length of 3 would shrink that average and make it depend on what other texts are included in the batch.

## Run the model locally

Use Python 3.13 on a CPU. The setup downloads the tokenizer and the approximately 90 MB ONNX model at a pinned revision. **ONNX** is a format for representing model computations across compatible runtimes. Keep the artifacts and installation scratch space inside `docs/RAG/code/.venv`. The model is loaded from disk during inference, so subsequent executions need no API key or network call.

```bash
mkdir -p .venv/work .venv/models/minilm
TMPDIR="$PWD/.venv/work" .venv/bin/python -B -m pip install --no-cache-dir \
  numpy==2.5.5 onnxruntime==1.23.2 tokenizers==0.22.2
alder_minilm_revision=1110a243fdf4706b3f48f1d95db1a4f5529b4d41
alder_minilm_source="https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/$alder_minilm_revision"
curl -fL "$alder_minilm_source/tokenizer.json" -o .venv/models/minilm/tokenizer.json
curl -fL "$alder_minilm_source/onnx/model.onnx" -o .venv/models/minilm/model.onnx
```

In `encode`, the tokenizer emits token IDs, attention masks, and type IDs for the model. The type IDs identify input segments. We encode single sequences here, so there is only one segment per example. Padding makes the batch rectangular. Truncation limits each input to 256 model tokens, so long passages should be segmented upstream if their endings matter. The model returns an array with three axes: batch, token position, and 384 coordinates per token. `[:, :, None]` adds a final axis to the mask, letting NumPy apply each mask value to all coordinates at a position. Summing over `axis=1` combines positions within each example. Dividing by the mask sum computes the mean for each example. The final division scales the vector to length one. The demonstration compares pairs with `@`, which multiplies corresponding coordinates and sums them when applied to two one-dimensional arrays. [Section 4.3](QA-4.3-similarity-measures.md) explains why length scaling matters for that comparison.

Run [`ch4_2_from_counts_to_transformers.py`](code/ch4_2_from_counts_to_transformers.py) from `docs/RAG/code` with `.venv/bin/python -B ch4_2_from_counts_to_transformers.py`.

```python
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from ch3_2_tokenization_and_normalization import analyze


class MiniLMEncoder:
    def __init__(self) -> None:
        assets = Path(__file__).resolve().parent / ".venv" / "models" / "minilm"
        self.tokenizer = Tokenizer.from_file(str(assets / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(assets / "model.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            raise ValueError("Supply at least one text")
        batch = self.tokenizer.encode_batch(texts)
        inputs = {
            "input_ids": np.asarray([entry.ids for entry in batch], dtype=np.int64),
            "attention_mask": np.asarray([entry.attention_mask for entry in batch], dtype=np.int64),
            "token_type_ids": np.asarray([entry.type_ids for entry in batch], dtype=np.int64),
        }
        token_vectors, = self.session.run(["last_hidden_state"], inputs)
        mask = inputs["attention_mask"][:, :, None].astype(np.float32)
        pooled = (token_vectors * mask).sum(axis=1) / mask.sum(axis=1)
        lengths = np.linalg.norm(pooled, axis=1, keepdims=True)
        if np.any(lengths == 0):
            raise ValueError("Cannot normalize a zero-length embedding")
        return pooled / lengths


def main() -> None:
    texts = [
        "How late can I place an order for it to leave today?",
        "Same-day dispatch closes at 16:00.",
        "Reset the label printer after a paper jam.",
    ]
    encoder = MiniLMEncoder()
    vectors = encoder.encode(texts)
    query_terms = Counter(analyze(texts[0]))
    exact_overlap = sum((query_terms & Counter(analyze(texts[1]))).values())
    policy_score = float(vectors[0] @ vectors[1])
    printer_score = float(vectors[0] @ vectors[2])

    assert vectors.shape == (3, 384)
    assert exact_overlap == 0
    assert policy_score > printer_score
    assert np.allclose(vectors[0], encoder.encode(texts[:1])[0], atol=1e-6)
    print("Query-policy count overlap:", exact_overlap)
    print("Batch shape:", vectors.shape)
    print(f"Policy similarity: {policy_score:.3f}")
    print(f"Printer similarity: {printer_score:.3f}")


if __name__ == "__main__":
    main()
```

```text
Query-policy count overlap: 0
Batch shape: (3, 384)
Policy similarity: 0.393
Printer similarity: 0.074
```

These scores are observations from three fictional texts and this pinned model. The query and policy score higher together than the query and unrelated printer excerpt. The count-vector check beside them shows why a representation based entirely on exact query words can miss this relationship. This does not establish quality for other paraphrases, languages, or policy exceptions.

## Try it yourself

Encode the first query on its own and then encode it in a batch with a much longer passage. Why should the first vector agree up to small floating-point differences?

**Solution.** The batch adds masked padding positions, and the model and pooling both receive the mask. The genuine token IDs are the same. During pooling, masked positions contribute zero and do not increase the denominator. The script checks this behavior on the example.

Now the retriever has vectors from a real encoder. [Section 4.3](QA-4.3-similarity-measures.md) works out how the choice of comparison affects what rises to the top.

## Sources

- [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781), Mikolov et al., 2013. Explains the word-prediction objectives used to learn static vectors.
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762), Vaswani et al., 2017. Introduces the attention-based transformer architecture and positional information.
- [Sentence-BERT](https://aclanthology.org/D19-1410/), Reimers and Gurevych, 2019. Describes adapting contextual models to produce comparable sentence embeddings.
- [all-MiniLM-L6-v2 model card at the pinned revision](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/README.md). Documents the 384-dimensional output, training objective, pooling, and input truncation.

Verified on: 2026-12-16
