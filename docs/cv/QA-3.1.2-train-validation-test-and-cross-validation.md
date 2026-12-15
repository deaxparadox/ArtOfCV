# 3.1.2 Train, Validation, Test, and Cross-Validation

Part of [3.1 Core Machine Learning Concepts](QA-3.1-core-ml-concepts.md). It follows [3.1.1 Supervised, Unsupervised, and Self-Supervised Learning](QA-3.1.1-learning-paradigms.md).

Each parcel makes four passes in front of a camera. A random split of photos puts some of those passes into training and the rest into evaluation. An image of the same crease, wrapper, and printed code can appear on both sides. If the deployed scanner faces unseen parcels, the evaluation has answered an easier question. **Data leakage** occurs when information that would be unavailable for the intended prediction ends up influencing model fitting or selection. Here, putting views of the same parcel on both sides leaks parcel identity across the evaluation boundary.

The script exaggerates that failure so its cause is visible. It generates 60 parcels, gives each a randomly chosen verdict, and creates four photos with almost the same numeric appearance feature per parcel. The feature is an artificial parcel fingerprint and has no population-level relationship to the verdict. The model predicts by finding the training feature nearest a new photo and copying that training photo's verdict. The fragment for one query makes the decision explicit:

```python
distances = np.abs(query_feature - train_x)
closest_row = distances.argmin()
predicted_verdict = train_y[closest_row]
```

If a new feature is `17.01` and the closest training feature is `16.99`, both might come from parcel 17. The predicted verdict is then the verdict the model already saw for that parcel. The same mechanism breaks when every photoset of parcel 17 is held out. A nearby parcel can have a completely different verdict. On the fixed simulation, a photo-level split reports **97.9%** accuracy and shares 33 parcel IDs across the training and validation sides. Splitting on whole parcels reports **56.2%** with no shared IDs. Both are results of the synthetic experiment, and the large drop comes from breaking the near-duplicate shortcut.

## 3.1.2.1 Assigning each split a job

The roles of the three sets help keep that second evaluation honest:

- The **training set** provides observations used to fit parameters, including any statistics learned during preprocessing, such as average brightness.
- The **validation set** guides choices made by the engineer, such as model family, degree of flexibility, or a score threshold. Choices like model degree and strength of a penalty are **hyperparameters** because the fitting procedure receives them as settings.
- The **test set** is held aside for a final assessment after those choices. Repeatedly using its results to decide what to change turns it into another validation set.

Split at the level of the deployment question. For new parcels, keep the whole parcel in one split. If deployment moves to a new warehouse, reserve sites to assess transfer. If the question is how last month's model will do next month, preserve time order and keep training before evaluation. **Stratification** tries to preserve class proportions in the splits. For rare damage it can help each validation fold include positives, provided parcel groups still stay together and the design matches deployment.

## 3.1.2.2 Rotating the validation fold

One grouped split can give an unusually easy or hard batch. In **k-fold cross-validation**, divide the development data into `k` subsets, or folds. Fit `k` times. Each fit trains on all but one fold and evaluates on the remaining fold. Rotate until every fold has been evaluated once. Here the 48 development parcels make four 12-parcel folds and 12 further parcels remain untouched as a test set. In each round the model fits 36 parcels and predicts on a different 12. The measured fold accuracies are 39.6%, 37.5%, 25.0%, and 56.2%, with a mean of 39.6%. The variation warns how unstable this deliberately useless fingerprint is across small groups. Neither the mean nor the spread is a guarantee for the next warehouse. The folds share much of their training data, so their scores are not independent measurements.

Fit learned transformations inside each fold using only its training rows, then apply those fitted transformations to that fold's validation rows. If the team selects a configuration by cross-validation, it can refit that configuration on the development data and assess it once on the reserved test data. When no final holdout is feasible, **nested cross-validation** uses inner folds to select settings and outer folds to evaluate the entire selection procedure. With the evaluation boundary fixed, we can inspect what changes as a model becomes more flexible.

## 3.1.2.3 Complete reference implementation

Run the [saved script](code/parcel_data_splits.py) from `docs/cv` with `python code/parcel_data_splits.py`. The checks ran with Python 3.13.11 and NumPy 2.3.5.

```python
"""Run the example for study unit 3.1.2."""

import numpy as np


def nearest_labels(train_x, train_y, query_x):
    distance = np.abs(query_x[:, None] - train_x[None, :])
    return train_y[distance.argmin(axis=1)]


def parcel_split_demo():
    rng = np.random.default_rng(31)
    parcel = np.repeat(np.arange(60), 4)
    # A repeated photo cue identifies the parcel but carries no label signal.
    x = parcel + rng.uniform(-0.04, 0.04, size=parcel.size)
    y = rng.integers(0, 2, size=60)[parcel]

    order = rng.permutation(len(x))
    train_rows, val_rows = order[:144], order[144:192]
    random_score = np.mean(nearest_labels(x[train_rows], y[train_rows], x[val_rows]) == y[val_rows])
    shared = np.intersect1d(parcel[train_rows], parcel[val_rows]).size

    groups = rng.permutation(60)
    train = np.isin(parcel, groups[:36])
    validation = np.isin(parcel, groups[36:48])
    test = np.isin(parcel, groups[48:])
    assert np.all(train.astype(int) + validation + test == 1)
    grouped_score = np.mean(nearest_labels(x[train], y[train], x[validation]) == y[validation])

    development = groups[:48]
    fold_scores = []
    for held_out_groups in np.array_split(development, 4):
        val = np.isin(parcel, held_out_groups)
        fit = ~val & ~test
        assert not np.intersect1d(parcel[fit], parcel[val]).size
        assert not (fit & test).any()
        prediction = nearest_labels(x[fit], y[fit], x[val])
        fold_scores.append(np.mean(prediction == y[val]))
    fold_text = ", ".join(f"{score:.1%}" for score in fold_scores)
    print(f"photo split: {random_score:.1%}, {shared} parcels on both sides")
    print(f"parcel split: {grouped_score:.1%}, 0 parcels on both sides")
    print(f"grouped development folds: {fold_text}; mean {np.mean(fold_scores):.1%}")
    assert random_score > 0.90 and random_score - grouped_score > 0.25


if __name__ == "__main__":
    parcel_split_demo()
```

## 3.1.2.4 Try it yourself

Four photos of parcel 17 have nearly identical features. If two go to training, one to validation, and one to test, does the test answer how well the model handles a new parcel? What split would answer that?

**Solution**

Validation and test both include an object from training. Put every photo of parcel 17 into one split, and apply the same rule to every other parcel so the held-out photos come from unseen parcels.

Continue to [3.1.3 Overfitting, Underfitting, and Regularization](QA-3.1.3-overfitting-underfitting-and-regularization.md).

## Sources

- Gareth James, Daniela Witten, Trevor Hastie, Robert Tibshirani, and Jonathan Taylor, [*An Introduction to Statistical Learning with Applications in Python*](https://link.springer.com/book/10.1007/978-3-031-38747-0), 2023, Chapters 2, 5, and 6. Covers supervised and unsupervised learning, squared-error bias and variance, resampling, and ridge regularization.
- Scikit-learn, [*Cross-validation: evaluating estimator performance*](https://scikit-learn.org/stable/modules/cross_validation.html), especially its sections on grouped and time-dependent data. Supports grouped splits, validation during selection, and reserving data for the final assessment.

Verified on: 2026-12-15
