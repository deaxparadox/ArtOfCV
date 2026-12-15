"""Fit linear and kernel SVMs to synthetic parcel contrast measurements."""

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def sample_parcels(rng, per_class):
    labels = np.repeat([0, 1], per_class)
    angle = rng.uniform(0, 2 * np.pi, size=len(labels))
    radius = rng.uniform(0.25, 0.65, size=len(labels)) + 0.85 * labels
    direction = np.column_stack((np.cos(angle), np.sin(angle)))
    return (radius[:, None] * direction
            + rng.normal(0, 0.10, size=direction.shape)), labels


def accuracy(model, features, labels):
    return np.mean(model.predict(features) == labels)


def main():
    rng = np.random.default_rng(322)
    train_x, train_y = sample_parcels(rng, 64)
    validation_x, validation_y = sample_parcels(rng, 80)
    test_x, test_y = sample_parcels(rng, 80)
    wrong = rng.choice(len(train_y), size=8, replace=False)
    train_y[wrong] = 1 - train_y[wrong]

    linear = make_pipeline(StandardScaler(), SVC(kernel="linear", C=1.0))
    linear.fit(train_x, train_y)

    candidates = []
    for c, gamma in ((0.1, 0.05), (1, 0.5), (10, 2), (100, 80)):
        model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=c, gamma=gamma))
        model.fit(train_x, train_y)
        validation_accuracy = accuracy(model, validation_x, validation_y)
        candidates.append((validation_accuracy, c, gamma, model))
        print(f"C={c:g}, gamma={gamma:g}: "
              f"train {accuracy(model, train_x, train_y):.1%}, "
              f"validation {validation_accuracy:.1%}")

    _, c, gamma, _ = max(candidates, key=lambda result: result[0])
    selected = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=c, gamma=gamma))
    selected.fit(np.vstack((train_x, validation_x)), np.r_[train_y, validation_y])
    linear.fit(np.vstack((train_x, validation_x)), np.r_[train_y, validation_y])
    linear_test = accuracy(linear, test_x, test_y)
    kernel_test = accuracy(selected, test_x, test_y)
    print(f"selected C={c:g}, gamma={gamma:g}")
    print(f"held-out accuracy: linear {linear_test:.1%}, RBF {kernel_test:.1%}")

    # Recover the decision score from similarities to the support vectors.
    scaled_query = selected[0].transform(test_x[:1])[0]
    svc = selected[-1]
    distance_squared = ((svc.support_vectors_ - scaled_query)**2).sum(axis=1)
    reconstructed = svc.dual_coef_[0] @ np.exp(-gamma * distance_squared) + svc.intercept_[0]
    np.testing.assert_allclose(reconstructed, selected.decision_function(test_x[:1])[0])
    assert kernel_test > 0.90 and kernel_test > linear_test + 0.15
    print("all checks passed")


if __name__ == "__main__":
    main()
