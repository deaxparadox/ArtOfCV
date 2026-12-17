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
