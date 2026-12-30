"""Shared Chapter 17 helpers: Chapter 15's corpus and a small local ColBERT."""
from pathlib import Path
import string

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from ch15_alder import CHUNKS, QUESTIONS, Retrievers

QUERY_MARK, PASSAGE_MARK, MASK = 1, 2, 103  # ids of [unused0], [unused1], [MASK]
QUERY_LENGTH = 32


class ColBERT:
    """One unit vector per token, as answerai-colbert-small-v1 was trained."""

    def __init__(self) -> None:
        assets = Path(__file__).resolve().parent / ".venv" / "models" / "colbert"
        self.tokenizer = Tokenizer.from_file(str(assets / "tokenizer.json"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(assets / "model_int8.onnx"), options,
            providers=["CPUExecutionProvider"],
        )

    def _run(self, ids: list[int], attention: list[int]) -> np.ndarray:
        feeds = {
            "input_ids": np.asarray([ids], dtype=np.int64),
            "attention_mask": np.asarray([attention], dtype=np.int64),
            "token_type_ids": np.zeros((1, len(ids)), dtype=np.int64),
        }
        wanted = {i.name for i in self.session.get_inputs()}
        vectors = self.session.run(
            None, {k: v for k, v in feeds.items() if k in wanted})[0][0]
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def _encode(self, text: str, mark: int, limit: int):
        encoded = self.tokenizer.encode(text)
        ids = encoded.ids[:limit - 1]
        tokens = encoded.tokens[:limit - 1]
        return ([ids[0], mark, *ids[1:]],
                [tokens[0], "[Q]" if mark == QUERY_MARK else "[D]", *tokens[1:]])

    def query(self, text: str) -> tuple[list[str], np.ndarray]:
        """Always QUERY_LENGTH vectors: the spare slots are filled with [MASK]."""
        ids, tokens = self._encode(text, QUERY_MARK, QUERY_LENGTH)
        spare = QUERY_LENGTH - len(ids)
        vectors = self._run(ids + [MASK] * spare, [1] * len(ids) + [0] * spare)
        return tokens + ["[MASK]"] * spare, vectors

    def passage(self, text: str) -> tuple[list[str], np.ndarray]:
        """One vector per token, with punctuation tokens dropped."""
        ids, tokens = self._encode(text, PASSAGE_MARK, 300)
        vectors = self._run(ids, [1] * len(ids))
        keep = [i for i, t in enumerate(tokens) if t not in string.punctuation]
        return [tokens[i] for i in keep], vectors[keep]


def maxsim(query: np.ndarray, passage: np.ndarray) -> float:
    """For each query vector take its best passage vector, then add them up."""
    return float((query @ passage.T).max(axis=1).sum())
