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
