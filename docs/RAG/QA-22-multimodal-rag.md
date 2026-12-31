# Chapter 22. Multimodal RAG

Alder's knowledge is not all typed paragraphs. A printer manual shows where paper jams with a red mark. A monthly report gives delay counts as bars. Depot notices are scanned paper in two columns. Someone records the screen or films the loading bay. A text-only pipeline reads part of this and loses the rest without saying so.

**Multimodal** RAG retrieves and reads more than one kind of input, or **modality**: text, images, audio, video. This chapter renders a few pages, loses information from them on purpose, and then recovers it in different ways.

The examples run from `docs/RAG/code` with `.venv/bin/python -B`, under Python 3.13. They share [`ch22_alder.py`](code/ch22_alder.py), which draws the pages and pictures with PyMuPDF, and [`ch22_clip.py`](code/ch22_clip.py), an image and text encoder. Install the OCR engine and download the model once, about 150 MB:

```bash
.venv/bin/python -m pip install rapidocr-onnxruntime==1.2.3
mkdir -p .venv/models/clip
R=6b7c523703ae26e39be4b03774966f8571c7f523
B=https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/$R
for f in onnx/vision_model_quantized.onnx \
         onnx/text_model_quantized.onnx tokenizer.json; do
  curl -L -o .venv/models/clip/$(basename $f) $B/$f
done
```

The video example also needs the `ffmpeg` command.

- [22.1 Documents are visual](QA-22.1-documents-are-visual.md)
- [22.2 The pipeline approach: OCR, layout, captions](QA-22.2-the-pipeline-approach.md)
- [22.3 The vision-language approach](QA-22.3-the-vision-language-approach.md)
- [22.4 Cross-modal embeddings](QA-22.4-cross-modal-embeddings.md)
- [22.5 Images, charts, video, audio and code](QA-22.5-images-charts-video-audio-and-code.md)
- [22.6 Passing images to generators](QA-22.6-passing-images-to-generators.md)
- [22.7 Indexing cost, storage and latency](QA-22.7-indexing-cost-storage-and-latency.md)
- [22.8 Security: poisoning what the retriever sees](QA-22.8-multimodal-poisoning.md)

[Back to the roadmap](README.md#chapter-22-multimodal-rag)
