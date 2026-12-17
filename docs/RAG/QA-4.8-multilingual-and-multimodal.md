# 4.8 Multilingual and multimodal embeddings

The same support tool now gets questions in Spanish and receives photos of printer panels. “¿Hasta qué hora puedo hacer un pedido para que salga hoy?” asks when a same-day order must be placed. The only applicable policy is written in English. A second ticket uploads a photo showing a paper jam. Both requests need a way to compare representations of inputs that differ from the available evidence.

## Align meaning across languages

A **multilingual embedding model** can encode inputs from several languages. **Cross-lingual retrieval** searches documents in a different language from the query. A model that accepts Spanish and English can still perform poorly at comparing them. Shared tokenization or equal vector length does not align their meanings by itself. Cross-lingual training can use paired translations, multilingual relevance labels, or other signals that bring comparable inputs together. LaBSE, short for language-agnostic BERT sentence embedding, is a research example that uses bilingual sentence pairs as part of its training.

Alder can also translate the query and use its existing English search stack. That gives it a vocabulary it can inspect, but the translation can alter a depot name, error code, unit, or time. If `E-4021` is present, preserve it in a structured lookup rather than relying on a translation to reproduce it. For cross-lingual evaluation, label a Spanish query, the applicable English passage, and competing passages that differ by depot or date. Measure both whether the correct English evidence was retrieved and whether the answer interpreted it correctly in Spanish. Those are separate checks.

## Compare across media only when the spaces agree

A **modality** is a kind of input, such as text, image, or audio. Some **multimodal embeddings** let different modalities share a comparison space. In a text-to-image model such as CLIP, a text encoder and image encoder are trained on matched images and captions so that compatible pairs can be compared by vector similarity. When a search finds a diagram of a printer after a text query, the usefulness of the result depends on the model’s training and the information visible in the image. A chart or screenshot may require reading precise text or understanding layout. An embedding can help find the page, while the answer still needs the exact code or number as evidence.

| Input | Retrieval choice in the Alder scenario |
|---|---|
| Text in another language | Use a cross-lingual text encoder or translate, with an exact route for identifiers. |
| Printer photo | Use an aligned image–text encoder to find similar diagrams. Use optical character recognition, or OCR, to extract a code when the characters determine the next step. |
| Printer audio | Compare a recorded sound with labeled examples using an aligned audio–text model. A speech transcript can capture spoken words and omit the mechanical noise. |
| Source code | Use a model trained to align natural-language descriptions with code. Retain exact symbol or path search for precise identifiers and versions. |

Text-to-audio systems such as CLAP train a shared audio–text comparison, while a model such as CodeBERT can support natural-language-to-code search. Code is usually tokenized as text or structured symbols. Its relevance criteria often depend on behavior, interfaces, and exact names, so it can need different training or tests from prose. For any modality, check that the particular encoders were trained for the comparison you intend.

## See what goes wrong with incompatible coordinates

The demo uses invented two-dimensional vectors and the dot helper from [Section 4.3](QA-4.3-similarity-measures.md). The text query points along its first coordinate. In an unaligned image space, the correct printer photo points along the second coordinate and the carrier photo along the first. A direct dot product selects the carrier. To demonstrate what alignment means, apply a known coordinate swap to the image vectors. The swap is a tiny **projection**, a mapping from one coordinate representation into another. Now the printer photo is aligned with the query. The script demonstrates the need for a shared space. A real multimodal model learns its mapping from data and does not generally use a simple axis swap.

Run [`ch4_8_multilingual_and_multimodal.py`](code/ch4_8_multilingual_and_multimodal.py) from `docs/RAG/code` with `.venv/bin/python -B ch4_8_multilingual_and_multimodal.py`.

```python
from ch4_3_similarity_measures import dot


def best_image(query: tuple[float, ...], images: dict[str, tuple[float, ...]]) -> str:
    return max(images, key=lambda image_id: dot(query, images[image_id]))


def main() -> None:
    query = (1.0, 0.0)
    native_image_vectors = {
        "printer-panel": (0.0, 1.0),
        "carrier-schedule": (1.0, 0.0),
    }
    raw_winner = best_image(query, native_image_vectors)
    aligned_vectors = {name: (y, x) for name, (x, y) in native_image_vectors.items()}
    aligned_winner = best_image(query, aligned_vectors)

    assert raw_winner == "carrier-schedule"
    assert aligned_winner == "printer-panel"
    print("Equal dimensions, unaligned spaces:", raw_winner)
    print("After the illustrative alignment:", aligned_winner)


if __name__ == "__main__":
    main()
```

```text
Equal dimensions, unaligned spaces: carrier-schedule
After the illustrative alignment: printer-panel
```

If no compatible encoders exist, keep separate retrieval paths and combine their results at the ranking or document level. For example, search an OCR transcript in a text index and a photo in an image index. Preserve the source and location so the generator can inspect the original excerpt, frame, or audio segment rather than reconstructing evidence from a vector.

## Try it yourself

Alder embeds Spanish questions with a multilingual text model and English policies with a different monolingual model. Both return 384 values. What would you verify before putting them into one similarity search?

**Solution.** Verify that the models were designed or aligned to produce vectors in a shared space. Matching dimensionality only lets the arithmetic run. Use a tested encoder configuration for both languages, or compare the separate systems through translation, score calibration, or candidate-level fusion.

A model’s description can tell you which comparisons are supported. [Section 4.9](QA-4.9-embedding-benchmarks.md) shows how to verify whether it performs those comparisons well on Alder’s tickets.

## Sources

- [Language-agnostic BERT Sentence Embedding](https://arxiv.org/abs/2007.01852), Feng et al., 2022. Describes learning sentence representations across languages using bilingual supervision.
- [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020), Radford et al., 2021. Describes CLIP’s aligned text and image representations.
- [Large-scale Contrastive Language-Audio Pretraining](https://arxiv.org/abs/2211.06687), Wu et al., 2023. Explores training aligned audio and text representations.
- [CodeBERT](https://aclanthology.org/2020.findings-emnlp.139/), Feng et al., 2020. Evaluates a model trained on natural and programming languages for code search.

Verified on: 2026-12-16
