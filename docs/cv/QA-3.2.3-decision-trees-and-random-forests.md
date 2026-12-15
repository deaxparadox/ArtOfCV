# 3.2.3 Decision Trees and Random Forests

Part of [3.2 Classical ML Applied to Images](QA-3.2-classical-ml-applied-to-images.md). It follows [3.2.2](QA-3.2.2-support-vector-machines.md), which fits a boundary in a transformed feature space.

The dock operator describes two reliable reasons to review a label. A strong crease is enough on its own. A gap in the border matters when the image has little glare, because reflections can erase the border of an intact label. The camera gives a score for each of those cues. A tree can express one decision for the crease and a different sequence of decisions for the gap.

## 3.2.3.1 Learn which question to ask

A **decision tree** routes each example through tests. An internal **node** compares one feature to a threshold and sends the example to one of two child nodes. A **leaf** stops asking questions and predicts from the training labels that reached it. A tree for the operator's rule might ask the following questions:

```text
crease > 0.72?
  yes -> review
  no  -> gap > 0.56?
           no  -> clear
           yes -> glare < 0.47?
                    yes -> review
                    no  -> clear
```

A parcel with crease 0.40, gap 0.63, and glare 0.20 reaches review by taking the no, yes, and yes branches. Change glare to 0.80 and the same gap now leads to clear. Each question cuts the feature space along one axis. Combining questions can model interactions, cases where the effect of one feature depends on another. The diagram shows the rule used to generate the simulator's labels. The trained model receives measurements and labels, then estimates its own questions and thresholds.

To choose a split, the training algorithm compares how mixed the classes are before and after each candidate question. One measure is **Gini impurity**, `1 - Σ p_c²`, where `p_c` is the fraction of examples in class `c` at a node. Four clear and four review cases have impurity `1 - 0.5² - 0.5² = 0.5`. If a candidate threshold sends three clear and one review case left, and one clear and three review cases right, each child has impurity `1 - 0.75² - 0.25² = 0.375`. Both have four examples, so the weighted child impurity is also 0.375 and the gain is `0.5 - 0.375 = 0.125`. Weighting by child size keeps a tiny pure group from getting the same influence as a large mixed one.

The learner applies this choice **greedily**. It takes the best available split at the current node, then repeats the search within each child. The decision depends on that node's examples and does not plan the whole tree in advance. A deep tree can ask enough questions about incidental features to isolate a mislabeled photo. Limits on depth or minimum leaf size make that harder. They serve the same aim as the [regularization controls in 3.1.3](QA-3.1.3-overfitting-underfitting-and-regularization.md), though the mechanism here is to restrict allowable splits.

## 3.2.3.2 Average trees that learned different rules

A **random forest** trains many trees. Each tree receives a **bootstrap sample**, a draw from the training rows with replacement, so some rows appear several times and others are absent. At each split, the algorithm normally considers a random subset of the features. Changing the rows gives the trees different evidence. Changing candidate features gives different cues a chance even when one strong cue would usually dominate the first split. Averaging tends to cancel errors when the trees make different mistakes. It has little effect on a mistake they all make, such as a shared shortcut in how the camera captures labels.

A scikit-learn classifier forest averages the class probabilities estimated by its trees. Each tree estimates a class probability from the class fraction in the reached leaf, and the forest chooses the class with the largest average. For example, three trees can estimate review fractions 0.49, 0.49, and 1.00. The average is 0.66 and selects review, although only one tree would select review on its own. The companion script verifies this averaging on a fitted parcel. Treat the resulting number as a score until its probability calibration has been checked on appropriate held-out data.

The simulator generates 400 training parcels and corrupts 32 verdicts. The three features in the diagram drive the label. Seven more features are independent noise and give a deep tree chances to learn accidents. The test set consists of 2,000 independent draws with the simulator's original labels. All three configurations are fixed before reading the test scores.

| Model | Training accuracy | Test accuracy | Test recall | Test false-positive rate |
| --- | ---: | ---: | ---: | ---: |
| Deep tree | 100.0% | 87.9% | 82.8% | 8.4% |
| Tree limited to depth 3 | 93.2% | 93.8% | 87.1% | 1.5% |
| Random forest | 96.5% | 98.0% | 95.7% | 0.4% |

The deep tree learns all 400 training verdicts, including the changed ones. The limited tree has fewer ways to follow them, and the forest does best on this test draw. The forest also uses a minimum leaf size of three, so the table compares model configurations and does not isolate averaging from that extra constraint. Recall and false-positive rate use the denominators from [3.1.5](QA-3.1.5-evaluation-metrics.md). A forest generally takes more memory and inference work than a single tree, and its decision is harder to trace as one readable path.

## 3.2.3.3 Complete reference implementation

Run [code/label_trees.py](code/label_trees.py) from `docs/cv` using the [section environment](QA-3.2-classical-ml-applied-to-images.md#running-the-examples). It was checked with Python 3.13.11, NumPy 2.3.5, and scikit-learn 1.7.2. The script generates its own data and checks the hand-calculated Gini gain and the forest's averaging rule.

```python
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
```

## 3.2.3.4 Try it yourself

A new split sends two clear parcels to a pure leaf and leaves two clear and four review parcels on the other side. Does its Gini gain beat the balanced split in the lesson?

**Solution**

The pure child contributes zero impurity. The other child has proportions 1/3 and 2/3, so its impurity is 4/9. Weighting by six of eight observations gives 1/3. The gain is `1/2 − 1/3 = 1/6`, larger than 0.125. If both were available, the learner would favor the new split on this criterion.

The tree can learn relationships among cues once they occupy fixed input columns. Real crops can contain a variable number of useful patches. Continue to [3.2.4 Bag of Visual Words](QA-3.2.4-bag-of-visual-words.md) to turn those patch sets into fixed-size inputs.

## Sources

- Scikit-learn, [*Decision Trees*](https://scikit-learn.org/1.7/modules/tree.html), version 1.7. Documents node splitting, Gini impurity, and practical controls on tree size.
- Scikit-learn, [*Ensembles*](https://scikit-learn.org/1.7/modules/ensemble.html#random-forests-and-other-randomized-tree-ensembles), version 1.7. Covers bootstrap samples, random feature subsets, and probability averaging in its forest implementation.
- Leo Breiman, [“Random Forests”](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf), 2001. Explains how randomization and the strength and correlation of individual trees affect a forest.

Verified on: 2026-12-15
