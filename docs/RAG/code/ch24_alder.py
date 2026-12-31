"""Shared Chapter 24: source sentences and a local entailment model."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

SOURCES = {
    "S1": "Alder accepts weekday orders until 15:30 for same-day dispatch.",
    "S2": "Refrigerated goods must be ordered before 12:00.",
    "S3": "On published holidays the order desk closes at 13:00.",
    "S4": "Goods can be sent back within 30 days of delivery.",
    "S5": "The box must be unopened.",
    "S6": "Refunds are paid within 10 days of receipt.",
}


class Entailment:
    """Does the premise entail, contradict, or not settle a claim?"""

    def __init__(self) -> None:
        folder = Path(__file__).resolve().parent / ".venv/models/nli"
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.model = ort.InferenceSession(
            str(folder / "model_quantized.onnx"),
            providers=["CPUExecutionProvider"])

    def __call__(self, premise: str, claim: str) -> dict[str, float]:
        pair = self.tokenizer.encode(premise, claim)
        logits = self.model.run(None, {
            "input_ids": np.array([pair.ids]),
            "attention_mask": np.array([pair.attention_mask])})[0][0]
        exp = np.exp(logits - logits.max())
        return dict(zip(("contradiction", "entailment", "neutral"),
                        (exp / exp.sum()).tolist()))


def label(scores: dict[str, float]) -> str:
    return max(scores, key=scores.get)
