# Chapter 24. Grounding, Citations and Attribution

Alder's assistant answers, "Weekday orders close at 15:30 [S1]." A dispatcher acts on it. Was the statement supported by S1? Was it true? Could the dispatcher have checked in five seconds?

Those are three different questions. This chapter gives each a method and a measurement, and shows where the automatic checks fail.

It builds on [Section 12.2](QA-12.2-grounding-and-insufficient-context.md), which asked the generator to stay within its evidence, and [Section 12.3](QA-12.3-citations-and-source-links.md), which resolved source labels. An instruction and a valid label do not show that the evidence supports the sentence.

The examples run from `docs/RAG/code` with `.venv/bin/python -B`, using `numpy`, `onnxruntime` and `tokenizers`. Section 24.5 also uses the reranking model and code of Chapter 16 and the handbooks of Chapter 19. They share [`ch24_alder.py`](code/ch24_alder.py): six source sentences and a small **natural language inference** (NLI) model. Given a **premise** and a **claim**, it scores three relations: the premise **entails** the claim (makes it true), **contradicts** it, or is **neutral** (does not settle it). Download it once, about 96 MB:

Inside `Entailment`, the model returns three raw scores, called **logits**. The **softmax** step, `exp / exp.sum()`, turns them into positive numbers that add to 1, one per relation.

```bash
mkdir -p .venv/models/nli
R=2a4f614a701367a02d51389039afc998faeda637
B=https://huggingface.co/Xenova/nli-deberta-v3-xsmall/resolve/$R
for f in onnx/model_quantized.onnx tokenizer.json; do
  curl -L -o .venv/models/nli/$(basename $f) $B/$f
done
```

- [24.1 Faithfulness and correctness](QA-24.1-faithfulness-vs-correctness.md)
- [24.2 Attribution methods](QA-24.2-attribution-methods.md)
- [24.3 Citation precision and recall](QA-24.3-citation-precision-and-recall.md)
- [24.4 Verifying answers after generation](QA-24.4-post-hoc-verification.md)
- [24.5 Abstention](QA-24.5-abstention.md)
- [24.6 Interfaces for checking sources](QA-24.6-verification-interfaces.md)

[Back to the roadmap](README.md#chapter-24-grounding-citations-and-attribution)
