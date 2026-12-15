# 3.2.1 k-Nearest Neighbors on Raw Pixels and Features

Part of [3.2 Classical ML Applied to Images](QA-3.2-classical-ml-applied-to-images.md). It develops the nearest-example rule used in [3.1.2](QA-3.1.2-train-validation-test-and-cross-validation.md).

The dock has a small collection of inspected label crops and wants a classifier it can debug one prediction at a time. An obvious first version is to retrieve the most similar inspected crops and let their labels vote. That puts the difficult choice in plain sight. When the worker nudges the crop a few pixels to the right, should a dark barcode bar stop resembling the bar in the training set?

## 3.2.1.1 From a crop to a vote

**k-nearest neighbors**, or **k-NN**, stores labeled training examples. To predict a new crop, measure its distance to the stored examples, take the `k` closest, and return the class with the most votes. Here `k` is a setting, or [hyperparameter](QA-3.1.2-train-validation-test-and-cross-validation.md), and the example counts every vote equally.

Walk through a one-number feature first. Suppose four crops have features `0.00, 0.20, 0.40, 0.45` and labels `clear, clear, review, clear`. For a new crop at `0.39`, the three closest are `0.40, 0.45, 0.20`, at distances `0.01, 0.06, 0.19`. With `k = 1` one nearby review label determines the result. With `k = 3` the other two crops outvote it. A larger neighborhood can damp the effect of one mislabeled example. It can also absorb small pockets of genuine damage into the more common clear class.

For a 20 × 20 grayscale crop, start with 400 numbers by flattening the pixel grid in row order. **Euclidean distance** is the square root of the sum of squared differences between corresponding coordinates. The code skips the square root because it preserves the order of nonnegative numbers. In this fragment from the reference implementation, `train` has one stored crop per row, `query` is one new feature vector, and `labels` stores clear as 0 and review as 1.

```python
distance_squared = ((train - query)**2).sum(axis=1)
neighbors = np.argsort(distance_squared, kind="stable")[:k]
votes = np.bincount(labels[neighbors])
prediction = votes.argmax()
```

Subtracting the same query from every stored row gives a difference for every coordinate. Summing along axis 1 leaves one distance per stored example. `argsort` returns row indices in increasing distance order. `bincount` then counts the class IDs at those indices. Tied distances preserve the training row order here, and a tied vote picks the smaller class ID. An odd `k` avoids equal vote totals between two classes, but equal distances can still change which crops enter the vote.

## 3.2.1.2 When nearer in pixels means less alike

The simulator isolates one nuisance variable, crop position. A clear crop has a vertical dark bar; a review crop has a horizontal dark streak. Both are idealized proxies for visual cues, with the same nominal width and brightness. The script fits on 60 independently generated crops whose marks are near the center. It evaluates 80 new crops drawn from those center positions and another 80 with marks near an edge. The groups differ by position, with brightness noise generated in the same way. This is a designed distribution shift, a change in the input distribution at evaluation.

For a noiseless shifted vertical bar and a centered vertical bar, the two bands share no pixels. Each band covers 40 pixels, so 80 positions disagree. A centered horizontal band crosses the shifted vertical band in four pixels. Now only `40 + 40 - 2 × 4 = 72` positions disagree. The smaller Euclidean distance goes to the **wrong** kind of mark. The simulated shift reverses the meaning of nearness even though the images still contain the same visual cues.

The amount of brightness change across the crop can describe orientation while giving less weight to the position. Use adjacent horizontal and vertical pixel differences to estimate the two directional gradients from [2.2.4](QA-2.2.4-edge-detection.md). Square them and average separately. A vertical bar creates strong horizontal differences at its sides, while a horizontal streak creates strong vertical differences. Moving the bar inside the crop mostly moves the same differences to new coordinates.

```python
dx = np.diff(images, axis=2)
dy = np.diff(images, axis=1)
features = np.column_stack(
    ((dx**2).mean(axis=(1, 2)), (dy**2).mean(axis=(1, 2)))
)
```

The image array is ordered as crop, row, column, so `axis=2` takes adjacent columns and `axis=1` takes adjacent rows. Averaging along the two spatial axes leaves two feature values per crop. The same k-NN routine can now compare those vectors.

| Representation with `k = 3` | Centered crops | Shifted crops |
| --- | ---: | ---: |
| Raw pixels | 100.0% | 0.0% |
| Pooled edge features | 100.0% | 100.0% |

The exact scores belong to this fixed synthetic experiment. Pooling removes most of the position cue that caused the failure, but it also discards where a streak occurred. If marks near the barcode matter more than marks in the margin, that missing position has practical value. Likewise, a large rotation changes the two directional averages, and a bar cropped at the boundary can lose one of its edges. A useful feature keeps the variation that matters to the label and reduces variation the model should ignore.

## 3.2.1.3 Instance storage and distance at deployment

A brute-force query compares `n` stored `D`-dimensional examples in about `nD` coordinate operations. The implementation also fully sorts the `n` distances, which costs on the order of `n log n` comparisons. Selecting only the closest few can avoid a complete sort. Raw pixels increase both the storage per training example and the cost of each distance calculation. In a large feature space, finding usable local neighborhoods may also require substantially more data. This family of difficulties is called the **curse of dimensionality**. A search index can speed up some lookups, while performance still depends on the representation and metric.

If one feature measures brightness on a 0–255 scale and another measures a fraction on a 0–1 scale, the larger-scale feature can dominate Euclidean distance. One common choice is to center and scale each coordinate using statistics fitted on the training data, then reuse the same transform at evaluation. The example's two gradient energies already share units, so it applies neither additional scaling nor distance weighting. Once the archive grows, the dock has reason to fit a boundary from its training examples instead of scanning them for every parcel.

## 3.2.1.4 Complete reference implementation

Run [code/image_knn.py](code/image_knn.py) from `docs/cv` with `python code/image_knn.py`. The checks ran with Python 3.13.11 and NumPy 2.3.5.

```python
"""Classify synthetic label crops by pixels or pooled edge features."""

import numpy as np


def make_crops(rng, per_class, positions):
    images, labels = [], []
    for label in (0, 1):
        for _ in range(per_class):
            image = rng.normal(0.75, 0.025, size=(20, 20))
            offset = rng.choice(positions)
            if label == 0:
                image[:, offset:offset + 2] -= 0.55
            else:
                image[offset:offset + 2, :] -= 0.55
            images.append(np.clip(image, 0, 1))
            labels.append(label)
    rows = rng.permutation(len(labels))
    return np.array(images)[rows], np.array(labels)[rows]


def edge_features(images):
    dx = np.diff(images, axis=2)
    dy = np.diff(images, axis=1)
    return np.column_stack(
        ((dx**2).mean(axis=(1, 2)), (dy**2).mean(axis=(1, 2)))
    )


def predict_knn(train, labels, queries, k):
    if not 1 <= k <= len(train):
        raise ValueError("k must be between 1 and the number of training examples")
    predictions = []
    for query in queries:
        distance_squared = ((train - query)**2).sum(axis=1)
        neighbors = np.argsort(distance_squared, kind="stable")[:k]
        votes = np.bincount(labels[neighbors])
        predictions.append(votes.argmax())
    return np.array(predictions, dtype=int)


def main():
    rng = np.random.default_rng(321)
    train, y_train = make_crops(rng, 30, [8, 9, 10])
    centered, y_centered = make_crops(rng, 40, [8, 9, 10])
    shifted, y_shifted = make_crops(rng, 40, [2, 3, 15, 16])

    scores = {}
    for name, encode in (("pixels", lambda x: x.reshape(len(x), -1)),
                         ("edge features", edge_features)):
        features = encode(train)
        for split, images, expected in (("centered", centered, y_centered),
                                        ("shifted", shifted, y_shifted)):
            predictions = predict_knn(features, y_train, encode(images), k=3)
            score = np.mean(predictions == expected)
            scores[name, split] = score
            print(f"{name:13s} {split}: {score:.1%}")

    training = np.array([[0.0], [0.2], [0.4], [0.45]])
    labels = np.array([0, 0, 1, 0])
    query = np.array([[0.39]])
    assert predict_knn(training, labels, query, 1)[0] == 1
    assert predict_knn(training, labels, query, 3)[0] == 0
    assert scores["pixels", "centered"] > 0.95
    assert scores["edge features", "shifted"] - scores["pixels", "shifted"] > 0.25
    print("all checks passed")


if __name__ == "__main__":
    main()
```

## 3.2.1.5 Try it yourself

1. Rotate the shifted vertical mark by 90 degrees. What happens to the two pooled features? Under what label definition would this be a failure?
2. Apply the same positional variation to the training crops. What do you expect the raw-pixel baseline to do on the shifted set?

**Solutions**

1. The horizontal and vertical difference energies swap. If the class should stay the same under rotation, the feature encodes a nuisance variable and the classifier may change its decision. If orientation distinguishes the two classes, the change can carry useful evidence.
2. Training examples at the shifted positions give the nearest-neighbor rule same-orientation crops with overlapping marks. Accuracy should improve on those positions. Testing other positions still matters, because the pixel representation keeps position sensitivity.

The neighbors that vote depend on the space in which we measure nearness. The next lesson uses the shape of that space to fit a classification boundary. Continue to [3.2.2 Support Vector Machines](QA-3.2.2-support-vector-machines.md).

## Sources

- Scikit-learn, [*Nearest Neighbors*](https://scikit-learn.org/1.7/modules/neighbors.html), version 1.7, Sections 1.6.2 and 1.6.4. Covers majority voting, distance metrics, brute-force search, and dimensionality effects.
- Gareth James et al., [*An Introduction to Statistical Learning with Applications in Python*](https://link.springer.com/book/10.1007/978-3-031-38747-0), 2023, Chapters 2 and 4. Supports the k-NN classification rule and the effect of neighborhood size on flexibility.

Verified on: 2026-12-15
