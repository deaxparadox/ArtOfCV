"""Shared Chapter 16 helpers: Chapter 15's corpus and a local cross-encoder."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from ch15_4_rank_and_score_fusion import rrf
from ch15_alder import CHUNKS, QUESTIONS, Retrievers, content


class CrossEncoder:
    def __init__(self) -> None:
        assets = Path(__file__).resolve().parent / ".venv" / "models" / "ce"
        self.tokenizer = Tokenizer.from_file(str(assets / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(assets / "model_quantized.onnx"), options,
            providers=["CPUExecutionProvider"],
        )

    def __call__(self, query: str, passages: list[str]) -> list[float]:
        """One relevance score (a logit, higher is better) per passage."""
        if not passages:
            return []
        batch = self.tokenizer.encode_batch([(query, p) for p in passages])
        inputs = {
            "input_ids": np.asarray([e.ids for e in batch], dtype=np.int64),
            "attention_mask": np.asarray(
                [e.attention_mask for e in batch], dtype=np.int64),
            "token_type_ids": np.asarray(
                [e.type_ids for e in batch], dtype=np.int64),
        }
        logits, = self.session.run(["logits"], inputs)
        return [float(row[0]) for row in logits]


class FirstStage:
    """Chapter 15's hybrid search: stop-word-free BM25 plus MiniLM, RRF."""

    def __init__(self) -> None:
        self.full = Retrievers()
        self.words = Retrievers({n: content(t) for n, t in CHUNKS.items()})

    def __call__(self, question: str, width: int = 5) -> list[str]:
        sparse = self.words.sparse(content(question), width)
        dense = self.full.dense(question, width)
        return [name for name, _ in rrf(sparse, dense)]
