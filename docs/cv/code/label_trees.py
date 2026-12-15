"""Compare trees and a random forest on synthetic label inspection features."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier


def make_examples(rng, count):
    x = rng.uniform(0, 1, size=(count, 10))
    crease, gap, glare = x[:, :3].T
    review = (crease > 0.72) | ((gap > 0.56) & (glare < 0.47))
    return x, review.astype(int)


def gini(counts):
    proportions = np.array(counts, dtype=float) / sum(counts)
    return 1 - np.sum(proportions**2)


def main():
    rng = np.random.default_rng(323)
    x_train, y_train = make_examples(rng, 400)
    x_test, y_test = make_examples(rng, 2000)
    noisy = rng.choice(len(y_train), size=32, replace=False)
    y_train[noisy] = 1 - y_train[noisy]

    impurity_after_split = (4 * gini([3, 1]) + 4 * gini([1, 3])) / 8
    np.testing.assert_allclose(gini([4, 4]) - impurity_after_split, 0.125)
    models = {
        "deep tree": DecisionTreeClassifier(random_state=323),
        "shallow tree": DecisionTreeClassifier(max_depth=3, random_state=323),
        "random forest": RandomForestClassifier(
            n_estimators=120, max_features="sqrt", min_samples_leaf=3,
            random_state=323,
        ),
    }
    test_accuracy = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        predicted = model.predict(x_test)
        test_accuracy[name] = np.mean(predicted == y_test)
        recall = np.mean(predicted[y_test == 1] == 1)
        false_alarm = np.mean(predicted[y_test == 0] == 1)
        print(f"{name:13s}: train {model.score(x_train, y_train):.1%}, "
              f"test {test_accuracy[name]:.1%}, recall {recall:.1%}, "
              f"false-positive rate {false_alarm:.1%}")

    forest = models["random forest"]
    parcel = np.array([[0.80, 0.18, 0.72] + [0.5] * 7])
    tree_scores = [tree.predict_proba(parcel)[0, 1] for tree in forest.estimators_]
    average_score = np.mean(tree_scores)
    np.testing.assert_allclose(average_score, forest.predict_proba(parcel)[0, 1])
    print(f"example forest review score: {average_score:.3f}")
    assert test_accuracy["random forest"] > test_accuracy["deep tree"]
    print("all checks passed")


if __name__ == "__main__":
    main()
