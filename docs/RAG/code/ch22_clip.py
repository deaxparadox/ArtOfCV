"""CLIP image and text encoders on ONNX Runtime."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from tokenizers import Tokenizer

MODELS = Path(__file__).resolve().parent / ".venv" / "models" / "clip"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def session(name: str) -> ort.InferenceSession:
    return ort.InferenceSession(str(MODELS / name),
                                providers=["CPUExecutionProvider"])


def prepare(image: np.ndarray) -> np.ndarray:
    picture = Image.fromarray(image)
    scale = 224 / min(picture.size)
    picture = picture.resize(
        (round(picture.width * scale), round(picture.height * scale)),
        Image.BICUBIC)
    left, top = (picture.width - 224) // 2, (picture.height - 224) // 2
    square = picture.crop((left, top, left + 224, top + 224))
    pixels = (np.asarray(square, np.float32) / 255 - MEAN) / STD
    return pixels.transpose(2, 0, 1)


def unit(rows: np.ndarray) -> np.ndarray:
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


class Clip:
    def __init__(self) -> None:
        self.vision = session("vision_model_quantized.onnx")
        self.text = session("text_model_quantized.onnx")
        self.tokenizer = Tokenizer.from_file(str(MODELS / "tokenizer.json"))

    def images(self, images: list[np.ndarray]) -> np.ndarray:
        # One at a time: this quantised model's output for an image
        # changes slightly with the other images in its batch.
        return unit(np.stack([self.vision.run(
            None, {"pixel_values": prepare(i)[None]})[0][0]
            for i in images]))

    def texts(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:  # one at a time, so no padding is needed
            ids = np.array([self.tokenizer.encode(text).ids], np.int64)
            rows.append(self.text.run(None, {"input_ids": ids})[0][0])
        return unit(np.stack(rows))
