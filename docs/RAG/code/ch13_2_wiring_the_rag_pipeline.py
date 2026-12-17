from dataclasses import dataclass
from pathlib import Path
from collections.abc import Callable

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from ch4_2_from_counts_to_transformers import MiniLMEncoder
from ch10_1_exact_vector_search import Vector, exact_top_k


DOCUMENTS = (
    ("handbook", "r2",
     "Depot A weekday orders close at 15:30 for same-day dispatch.\n\n"
     "Depot A published holiday orders close at 13:00.\n\n"
     "Depot B weekday orders close at 17:00 for same-day dispatch."),
    ("printer", "r1",
     "E-4021: restart the label printer and check its connection.\n\n"
     "E-4022: clear the paper jam in the label printer."),
    ("carrier", "r1", "The carrier collects loaded vans at 17:00."),
    ("routing", "r1", "Orders from Bay 7 are processed by Depot B."),
)
QUESTION = "What time do Depot A weekday orders close for same-day dispatch?"


@dataclass(frozen=True)
class Trace:
    retrieved: tuple[tuple[str, float], ...]
    packed: tuple[str, ...]
    prompt: str
    answer: str


def ingest() -> dict[str, str]:
    chunks = {}
    for document, revision, body in DOCUMENTS:
        for ordinal, paragraph in enumerate(body.split("\n\n"), start=1):
            if paragraph.strip():
                chunks[f"{document}/{revision}/{ordinal}"] = paragraph.strip()
    return chunks


def render(question: str, evidence: list[tuple[str, str]]) -> str:
    lines = "\n".join(f"[{name}] {body}" for name, body in evidence)
    return (
        "Answer the question using the evidence below.\n"
        f"Evidence:\n{lines}\nQuestion: {question}\nAnswer:"
    )


class Pipeline:
    def __init__(self, encoder: MiniLMEncoder) -> None:
        self.encoder = encoder
        self.chunks = ingest()
        embeddings = encoder.encode(list(self.chunks.values())).tolist()
        self.index: dict[str, Vector] = {
            name: tuple(vector)
            for name, vector in zip(self.chunks, embeddings, strict=True)
        }

    def run(
        self, question: str, generate: Callable[[str], str], *,
        k: int = 1, minimum: float = 0.38, max_chars: int = 512,
    ) -> Trace:
        prompt = render(question, [])
        if len(prompt) > max_chars:
            raise ValueError("Question and instructions exceed the fixture budget")
        query = tuple(self.encoder.encode([question])[0].tolist())
        # Every indexed record belongs to the authorized fixture snapshot.
        hits = exact_top_k(query, self.index, set(self.index), k)
        evidence: list[tuple[str, str]] = []
        for name, score in hits:
            if score < minimum:
                continue
            trial = [*evidence, (name, self.chunks[name])]
            rendered = render(question, trial)
            if len(rendered) <= max_chars:
                evidence, prompt = trial, rendered
        answer = generate(prompt) if evidence else "Insufficient evidence."
        return Trace(tuple(hits), tuple(name for name, _ in evidence), prompt, answer)


def quote_first_passage(prompt: str) -> str:
    return prompt.split("\nEvidence:\n", 1)[1].splitlines()[0]


class FlanGenerator:
    def __init__(self) -> None:
        assets = Path(__file__).resolve().parent / ".venv" / "models" / "flan-t5-small"
        self.tokenizer = Tokenizer.from_file(str(assets / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.encoder = ort.InferenceSession(
            str(assets / "encoder_model_quantized.onnx"), options,
            providers=["CPUExecutionProvider"],
        )
        self.decoder = ort.InferenceSession(
            str(assets / "decoder_model_quantized.onnx"), options,
            providers=["CPUExecutionProvider"],
        )

    def __call__(self, prompt: str) -> str:
        encoded = self.tokenizer.encode(prompt)
        if len(encoded.ids) > 512:
            raise ValueError("Prompt exceeds the demo's 512-token input cap")
        input_ids = np.asarray([encoded.ids], dtype=np.int64)
        mask = np.asarray([encoded.attention_mask], dtype=np.int64)
        hidden, = self.encoder.run(
            ["last_hidden_state"], {"input_ids": input_ids, "attention_mask": mask},
        )
        # This checkpoint starts decoding with its padding token.
        tokens = [0]
        for _ in range(24):
            logits, = self.decoder.run(["logits"], {
                "input_ids": np.asarray([tokens], dtype=np.int64),
                "encoder_attention_mask": mask,
                "encoder_hidden_states": hidden,
            })
            next_token = int(logits[0, -1].argmax())
            if next_token == 1:
                break
            tokens.append(next_token)
        return self.tokenizer.decode(tokens, skip_special_tokens=True)


if __name__ == "__main__":
    pipeline = Pipeline(MiniLMEncoder())
    generator = FlanGenerator()
    result = pipeline.run(QUESTION, generator)
    assert result.packed == ("handbook/r2/1",)
    print("Chunks indexed:", len(pipeline.chunks))
    print("Prompt:\n" + result.prompt)
    print("Model answer:", result.answer)
    print("Evidence supplied:", result.packed)
    changed = result.prompt.replace("15:30", "15:00")
    print("Model answer with edited evidence:", generator(changed))
