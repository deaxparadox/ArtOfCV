# 3.2.2 Support Vector Machines and the Kernel Trick

Part of [3.2 Classical ML Applied to Images](QA-3.2-classical-ml-applied-to-images.md). It builds on the feature representation in [3.2.1](QA-3.2.1-k-nearest-neighbors.md).

The dock replaces its image archive lookup with a model that takes two measurements from a rectified label crop. Each measurement is the contrast in one small patch relative to an intact reference. Both patches tend to be close to the reference for clear labels. A crease can darken a patch or produce a bright reflection, so a large deviation in either direction can signal damage. If the team plots the measurements, clear parcels occupy the middle and review cases surround them. Can a classifier learn that shape from labeled examples?

## 3.2.2.1 From a separating line to a margin

Start with a simpler arrangement. If every clear example is on the left and every review example on the right, many lines could separate the groups. A line just next to a clear example may classify a new photo differently after a tiny measurement error. A **support vector machine** (SVM) prefers a separator with a wide **margin**, a band on either side of the boundary before the closest training examples. A wide band leaves room for some movement in feature space.

A linear boundary has equation `w · x + b = 0`. The vector `w` points perpendicular to the boundary, `x` holds the two patch measurements, and `b` shifts the boundary. The model predicts from the sign of `w · x + b`. For labels encoded as `y = -1` and `y = +1`, the product `y(w · x + b)` is positive when the sign agrees with the label. Choose the scale so the two reference sides of the margin are where the score is `-1` and `+1`. The distance between those sides is `2 / ‖w‖`, because moving a unit distance perpendicular to the boundary changes the score by `‖w‖`.

Suppose the learner sees a mislabeled crop inside the other group. Forcing every point outside the margin on the correct side can make the separator impossible. A **soft margin** lets points violate the margin at a cost. A point's cost before weighting, called **hinge loss**, is `max(0, 1 - y(w · x + b))`. At signed score 1.2 the loss is zero. At 0.3 the prediction is correct but too close to the boundary, so the loss is 0.7. At −0.4 the prediction is wrong and the loss is 1.4. The linear soft-margin objective adds half the squared length of `w` to `C` times the sum of these losses. Large `C` makes violations expensive. Smaller `C` gives the model more room to tolerate a suspicious label. The training points with nonzero weight in the fitted solution are **support vectors**. In the separable case the closest points support the margin. In a soft-margin fit, points inside it or on the wrong side can also matter.

## 3.2.2.2 A line in a space the camera did not supply

Go back to the dock's contrast measurements. A line in the original plane cannot isolate the center from cases around it. A feature such as `x₁² + x₂²` measures how far the crop departs from the center in any direction. In the transformed space, a threshold on that single number separates small deviations from large ones. This suggests fitting a linear separator in a richer feature space.

A **kernel** gives the dot product of two examples in a feature space, sometimes without constructing the transformed feature vectors. To see how, take input vectors `a = (a₁, a₂)` and `x = (x₁, x₂)`. Imagine mapping each into the vector of squared terms and the scaled cross term:

```text
phi(x) = (x1^2, sqrt(2) x1 x2, x2^2)
phi(a) dot phi(x) = (a1 x1 + a2 x2)^2
```

The identity follows by multiplying the three transformed coordinates and expanding the square on the right. The ordinary dot product of the two inputs, squared, gives the same answer as explicitly building both transformed vectors. The **kernel trick** is to use this identity wherever the training or prediction calculation needs the transformed dot product. This lets the linear separator in the feature space correspond to a curved boundary in the original measurements.

The script uses the **radial basis function** (RBF) kernel, `K(a, x) = exp(-γ ‖a - x‖²)`. Here `γ`, written `gamma` in the code, controls how quickly similarity falls with distance. At `γ = 0.5` a support vector 0.5 units away has similarity about 0.882, while one 2 units away has similarity about 0.135. Increasing `γ` makes those contributions more local. The fitted classifier sums the similarities to its support vectors, weighted by signed coefficients learned during training, and adds the intercept. Unlike a k-NN vote, that sum can give different influences to different stored points. A kernel SVM still evaluates similarities at prediction time, and a model with many support vectors can be expensive to serve.

## 3.2.2.3 Select a boundary before opening the test set

The example represents a crop by two synthetic patch measurements. It places clear and review observations in inner and outer rings, adds Gaussian measurement noise, and flips eight training labels to represent inspection errors. There are 128 training observations, 160 validation observations, and 160 test observations. All three sets come from independent draws in the same simulator. This isolates what the boundary can express and how it responds to noisy training labels.

The fragment below fits one candidate. `StandardScaler` learns the mean and standard deviation of each column from its training data. `make_pipeline` applies that fitted transformation before passing the features to the SVM. A distance in the RBF kernel is then measured in the scaled feature space. As in [3.1.2](QA-3.1.2-train-validation-test-and-cross-validation.md), keeping scaling inside the fitting pipeline keeps the validation observations out of that calculation.

```python
model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=c, gamma=gamma))
model.fit(train_x, train_y)
validation_accuracy = accuracy(model, validation_x, validation_y)
```

| `C` | `gamma` | Training accuracy | Validation accuracy |
| ---: | ---: | ---: | ---: |
| 0.1 | 0.05 | 51.6% | 50.0% |
| 1 | 0.5 | 93.8% | 99.4% |
| 10 | 2 | 93.8% | 96.2% |
| 100 | 80 | 100.0% | 93.8% |

The highly local, high-penalty fit can follow the flipped labels and has the best training accuracy. Validation favors the smoother boundary. These settings change `C` and `gamma` together, so the table compares configurations and does not isolate either parameter's effect. After selecting the configuration, the script refits it and the fixed linear baseline on the combined development data. On the held-out simulated set, the linear version scores 63.1% and the RBF version 99.4%. The data deliberately favors a curved boundary. It says nothing about a real camera's damage rate or feature quality.

## 3.2.2.4 Complete reference implementation

Run [code/image_svm.py](code/image_svm.py) from `docs/cv` after installing NumPy and scikit-learn in the [section environment](QA-3.2-classical-ml-applied-to-images.md#running-the-examples). The script was run with Python 3.13.11, NumPy 2.3.5, and scikit-learn 1.7.2. It also reconstructs one library prediction score directly from the fitted support vectors, coefficients, and intercept.

```python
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
```

## 3.2.2.5 Try it yourself

1. If both scaled contrasts are doubled and `gamma` is held fixed, how does the RBF kernel value between two points change?
2. Add an explicit feature for squared radius and try a linear SVM with it. What part of the original problem has the feature now solved?

**Solutions**

1. Squared distance grows by four, so the similarity decays as though `gamma` were four times larger. Dividing `gamma` by four preserves the similarities under this uniform rescaling.
2. A boundary can now separate inner from outer observations by thresholding the new feature. A more complex model was useful because of how the original inputs represented the difference. Supplying this feature moves some of the burden from fitting to feature design.

A kernel lets us choose how similarity shapes a boundary. The next lesson learns a sequence of boundaries by asking one feature question at a time. Continue to [3.2.3 Decision Trees and Random Forests](QA-3.2.3-decision-trees-and-random-forests.md).

## Sources

- Scikit-learn, [*Support Vector Machines*](https://scikit-learn.org/1.7/modules/svm.html), version 1.7. Covers linear and kernel decision functions, support vectors, feature scaling, and the soft-margin formulation.
- Scikit-learn, [*RBF SVM Parameters*](https://scikit-learn.org/1.7/auto_examples/svm/plot_rbf_parameters.html), version 1.7. Explains the roles of `C` and `gamma` and shows how validation responds to their joint settings.
- Gareth James et al., [*An Introduction to Statistical Learning with Applications in Python*](https://link.springer.com/book/10.1007/978-3-031-38747-0), 2023, Chapter 9. Supports the margin geometry, hinge loss, and kernel interpretation.

Verified on: 2026-12-15
