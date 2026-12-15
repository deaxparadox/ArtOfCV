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
