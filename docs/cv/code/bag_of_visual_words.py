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
