# 3.2.4 Bag of Visual Words

Part of [3.2 Classical ML Applied to Images](QA-3.2-classical-ml-applied-to-images.md). It combines local image descriptions with the fixed-vector classifier from [3.2.2](QA-3.2.2-support-vector-machines.md).

After a camera remount, scratches and barcode bars that used to fall on the left of the crop now appear on the right. The raw-pixel classifier learned where to expect them. The dock team wants a representation that can say a crop contains several patches resembling a horizontal scratch even when the patches change position. A crop may also contain more detectable corners than the previous one. How can we turn either crop into a vector with the same meaning in every column?

## 3.2.4.1 From local patches to a shared vocabulary

Cut the crop into small patches and describe each patch with a numeric vector called a **descriptor**. Chapter 2 used [SIFT descriptors](QA-2.3.2-sift.md) around detected keypoints to match locations between views. Here we only need recurring patterns, and a regular grid makes the experiment easy to inspect. The script splits a 24 × 24 crop into sixteen nonoverlapping 6 × 6 patches. Each descriptor is the 36 grayscale values after subtracting that patch's mean. This cancels a uniform brightness offset and keeps the pattern of deviations from the mean.

If two patch descriptors almost agree, it is useful to count them together. Collect descriptors from the training images and cluster them with **k-means**. Starting with `k` tentative centers, assign each descriptor to its nearest center under Euclidean distance. Then replace each center with the mean of its assigned descriptors. Repeat the assignment and update. The fit seeks centers with small total squared distance to their assigned descriptors. Different initial centers can lead to different solutions, so the experiment tries multiple initializations.

For a two-number illustration, consider centers `(0.8, 0.2)` and `(0.1, 0.8)`. A new descriptor `(0.7, 0.1)` has squared distances `0.02` and `0.85` to them, so it belongs to the first center. The real experiment uses 36 numbers per descriptor. Each fitted center is a **visual word** and the list of centers is the **vocabulary**. Assigning a continuous descriptor to one word ID is called **vector quantization**. The ID does not name a semantic object, such as a tear. It identifies a pattern cluster and can be useful to a classifier even when people struggle to name it.

```text
training patches --> fit centers --> fixed vocabulary
new image --> patches --> nearest centers --> count words
```

Although clustering uses no inspection labels, fitting it on test images would still let the vocabulary adapt to those images. Fit the vocabulary on training descriptors only, then keep it fixed for validation, testing, and serving. If vocabulary size is selected by cross-validation, learn each candidate vocabulary inside each training fold, just as [3.1.2](QA-3.1.2-train-validation-test-and-cross-validation.md) does for learned transformations.

## 3.2.4.2 Count the words in each crop

Suppose the nearest centers for four patches are `[2, 0, 2, 3]` in a vocabulary of four words. Count word IDs 0 through 3 in that order to get `[1, 0, 2, 1]`. Divide by four to get `[0.25, 0, 0.50, 0.25]`. Normalizing by the descriptor count makes each bin a share of the crop's observations. This can help when different crops yield different numbers of descriptors. It also discards the absolute count, which can matter if feature density is useful. With no detected descriptors, this implementation uses an all-zero vector. In a workflow using keypoint detection, that absence is worth tracking because it can come from blur, a smooth patch, or a crop failure.

For one nonempty patch set, the two steps in the reference script are:

```python
word_ids = vocabulary.predict(patches)
counts = np.bincount(word_ids, minlength=vocabulary.n_clusters)
features = counts / len(word_ids)
```

The first line assigns each patch to one center. The second keeps the output width equal to the vocabulary size even if no patch matches the last word. With many crops, there is one row of these features per crop, ready for a classifier. Since the representation records a multiset of words and ignores their order, it is called a **bag of visual words**.

This pattern predates modern deep vision systems. Csurka and colleagues used clustered local descriptors and histograms for image categorization. Sivic and Zisserman used visual words for retrieving object appearances in video, where a query needs relevant frames instead of one class label per image. Both illustrate the same reuse of a vocabulary across images. Our dock crop experiment is a simplified classification example.

## 3.2.4.3 What improves when the crop moves

The simulator makes clear crops with six vertical patches, one horizontal patch, and one diagonal patch. Review crops have two vertical, five horizontal, and one diagonal. Both have eight blank patches. Each patch gets brightness variation and Gaussian noise. Within each crop the marked patches are shuffled among the available eight grid positions.

The training crops put all marks in the left half. The independent evaluation crops put all marks in the right half. Fit a linear SVM on raw pixel vectors and another linear SVM with the same `C` on the normalized word histograms. The vocabulary is learned from the training side only. On the 160 held-out right-half crops, the pixel version scores **50.0%** and the histogram version **100.0%**. The experiment moves complete tiles by grid-aligned amounts and keeps their local appearances nearly the same. It demonstrates why a histogram can help under that shift. It cannot establish invariance to arbitrary repositioning, rescaling, rotation, or changing lighting.

There is another consequence of ignoring patch order. Imagine a label with all five horizontal marks inside the barcode and one with the same five marks in the margin. If their patch descriptors are the same up to permutation, their histograms are identical. The script verifies this by permuting a patch set and comparing the two features. If the dock later needs to distinguish those cases, it could compute a separate histogram for the barcode region and the margin, then concatenate them. That restores coarse location while still pooling within each region.

A small vocabulary can place a useful scratch and a barcode patch in the same bin. A very large vocabulary costs more per assignment and can split nearby patterns into many infrequent bins. Choose the vocabulary size on development images that reflect the capture conditions the model will actually face.

## 3.2.4.4 Complete reference implementation

Run [code/bag_of_visual_words.py](code/bag_of_visual_words.py) from `docs/cv` using the [section environment](QA-3.2-classical-ml-applied-to-images.md#running-the-examples). It was checked with Python 3.13.11, NumPy 2.3.5, and scikit-learn 1.7.2. The classifier comparisons, histogram normalization, empty-input convention, and permutation check all run from the same script.

```python
"""Encode synthetic label crops with a vocabulary learned from patches."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits


def make_images(rng, per_class, active_slots):
    patterns = np.zeros((4, 6, 6))
    patterns[1, :, 2:4] = -0.5
    patterns[2, 2:4, :] = -0.5
    np.fill_diagonal(patterns[3], -0.5)
    images, labels = [], []
    for label in (0, 1):
        for _ in range(per_class):
            # Both classes contain eight marked tiles and eight blank tiles.
            kinds = [1] * 6 + [2, 3] if label == 0 else [1] * 2 + [2] * 5 + [3]
            tiles = np.zeros(16, dtype=int)
            tiles[active_slots] = rng.permutation(kinds)
            patches = patterns[tiles] + rng.uniform(0.65, 0.85, size=(16, 1, 1))
            patches = patches + rng.normal(0, 0.03, size=patches.shape)
            image = patches.reshape(4, 4, 6, 6).transpose(0, 2, 1, 3).reshape(24, 24)
            images.append(image)
            labels.append(label)
    return np.array(images), np.array(labels)


def describe(images):
    tiles = images.reshape(-1, 4, 6, 4, 6).transpose(0, 1, 3, 2, 4)
    patches = tiles.reshape(len(images), 16, 36)
    return patches - patches.mean(axis=2, keepdims=True)


def histogram(word_ids, vocabulary_size):
    counts = np.bincount(word_ids, minlength=vocabulary_size)
    return counts / len(word_ids) if len(word_ids) else counts.astype(float)


def encode(vocabulary, patch_sets):
    size = vocabulary.n_clusters
    features = []
    for patches in patch_sets:
        word_ids = vocabulary.predict(patches) if len(patches) else np.array([], dtype=int)
        features.append(histogram(word_ids, size))
    return np.array(features)


def main():
    rng = np.random.default_rng(324)
    left = np.array([0, 1, 4, 5, 8, 9, 12, 13])
    right = left + 2
    train, y_train = make_images(rng, 60, left)
    test, y_test = make_images(rng, 80, right)
    train_patches, test_patches = describe(train), describe(test)

    # The numeric word IDs are arbitrary. Fit the vocabulary on training patches only.
    with threadpool_limits(limits=1):
        vocabulary = KMeans(n_clusters=4, n_init=10, random_state=324)
        vocabulary.fit(train_patches.reshape(-1, 36))
        train_words = encode(vocabulary, train_patches)
        test_words = encode(vocabulary, test_patches)

        raw = SVC(kernel="linear", C=1.0)
        raw.fit(train.reshape(len(train), -1), y_train)
        words = SVC(kernel="linear", C=1.0)
        words.fit(train_words, y_train)

        raw_accuracy = raw.score(test.reshape(len(test), -1), y_test)
        word_accuracy = words.score(test_words, y_test)
        print(f"held-out right-half crops: pixels {raw_accuracy:.1%}, words {word_accuracy:.1%}")

        original = train_patches[:1]
        permuted = original[:, rng.permutation(original.shape[1])]
        assert not np.array_equal(original, permuted)
        np.testing.assert_allclose(encode(vocabulary, original), encode(vocabulary, permuted))

    np.testing.assert_allclose(histogram(np.array([2, 0, 2, 3]), 4), [0.25, 0, 0.5, 0.25])
    np.testing.assert_array_equal(histogram(np.array([], dtype=int), 4), np.zeros(4))
    np.testing.assert_allclose(test_words.sum(axis=1), 1)
    assert word_accuracy > 0.95 and word_accuracy > raw_accuracy + 0.25
    print("all checks passed")


if __name__ == "__main__":
    main()
```

## 3.2.4.5 Try it yourself

1. All the descriptors in the worked example get duplicated after the detector starts examining overlapping windows. What happens to the raw counts and normalized histogram?
2. Move the synthetic mark by three pixels instead of moving it exactly one tile. What part of the pipeline could change even if the overall crop still contains the same marks?

**Solutions**

1. Each raw count doubles. The total count doubles too, so the normalized histogram is unchanged. Selective duplication would change the proportions.
2. The regular grid can now split the mark across different patches. Those descriptors can be assigned to different centers. The histogram ignores the order of its input descriptors, and shifting the image can change the descriptors themselves.

In this pipeline, the descriptor chooses what each patch can say and the histogram chooses what the crop can remember. Section 3.3 takes up how a model can learn useful intermediate features from a prediction objective.

## Sources

- Gabriella Csurka et al., [“Visual Categorization with Bags of Keypoints”](https://www.ece.uvic.ca/~aalbu/computer%20vision%202009/Csurka%202004%20bag%20of%20keypoints.pdf), 2004, Sections 1–3. Describes visual vocabularies, descriptor quantization, orderless histograms, and classification.
- Josef Sivic and Andrew Zisserman, [“Video Google: A Text Retrieval Approach to Object Matching in Videos”](https://www.robots.ox.ac.uk/~vgg/publications/2003/Sivic03/sivic03.pdf), 2003. Describes vector quantization of local descriptors into visual words for video retrieval.
- Scikit-learn, [*Clustering, K-means*](https://scikit-learn.org/1.7/modules/clustering.html#k-means), version 1.7. Supports nearest-center assignment, the squared-distance objective, iterative center updates, and the role of initialization.

Verified on: 2026-12-15
