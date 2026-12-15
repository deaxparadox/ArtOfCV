# 3.1.3 Overfitting, Underfitting, and Regularization

Part of [3.1 Core Machine Learning Concepts](QA-3.1-core-ml-concepts.md). It follows [3.1.2 Train, Validation, Test, and Cross-Validation](QA-3.1.2-train-validation-test-and-cross-validation.md).

While investigating false alarms, the team measures actual crease width for a calibration sample. Let `x` be an image-derived crease feature scaled to the interval from −1 to 1, and `y` the measured width in millimeters. To separate the behavior of the fitting procedure from the quality of the camera, simulate widths around a smooth relationship with independent measurement noise. Fit a model on 15 observations, then check it on 100 fresh measurements across the same range.

A degree-zero polynomial predicts a constant width. Even with well-labeled photos it has no way to make the width increase or bend as the feature changes. This is **underfitting**, because the model cannot express the relationship the data requires. A cubic has four learned coefficients, one for each of `1, x, x², x³`. For `x = 0.5` these inputs to the model are `[1, 0.5, 0.25, 0.125]`. If the fitted weights were `[2, 0.8, 0.9, -0.35]`, their weighted sum would be about `2.58` mm. The intercept of 2 is the predicted width at `x = 0`.

## 3.1.3.1 Making flexibility measurable

The script uses least squares to choose the weights. For each training row it squares the difference between the prediction and the measured width, then adds the squares across rows. The weights minimize that sum. Dividing the sum by the number of measurements gives **mean squared error** (MSE), measured here in squared millimeters. The matrix passed to NumPy contains one row of powers per photo. In this fragment, `increasing=True` puts the constant in column zero, followed by the powers in increasing order.

```python
features = np.vander(x, N=degree + 1, increasing=True)
weights = np.linalg.lstsq(features, y, rcond=None)[0]
```

## 3.1.3.2 Charging for large coefficients

A degree-12 polynomial has more ways to bend between the same 15 points. It brings down training loss by following departures that came from the noise. When those departures fail to repeat in validation, error rises. That is **overfitting**. The degree-12 fit can still be useful if we make extreme coefficients expensive. This is **regularization**. The script uses a ridge penalty, the sum of the squared non-intercept weights multiplied by a setting `λ`. When `λ = 0.05`, a weight of 3 contributes `0.05 × 3² = 0.45` to the training objective. Large coefficients are still available when they improve the fit enough to pay that cost.

The regularized fit uses the same least-squares call. It appends one row for each penalized coefficient. That row alone predicts `√λ` times the coefficient and has target zero. Squaring this extra residual adds exactly the corresponding penalty. The intercept has no penalty row, so the model can adjust the overall level without paying for that change. MSE on both sets is still computed from real observations in the simulation, with the penalty excluded from the reported error.

| Degree | Penalty `λ` | Training MSE | Validation MSE |
| ---: | ---: | ---: | ---: |
| 0 | 0 | 0.2789 | 0.2151 |
| 3 | 0 | 0.0304 | 0.0298 |
| 12 | 0 | 0.0052 | 0.1591 |
| 12 | 0.05 | 0.0263 | 0.0312 |

In this run the cubic has the lowest validation error. Regularizing the degree-12 fit makes its training error about five times larger but cuts its validation error by about 80%. It does so by changing what the fit is willing to learn from the same data. The experiment keeps the feature scale fixed because the meaning of a coefficient's magnitude depends on the scale on which its input is measured. To see what the noise is doing to the fitted curves, we need to repeat the fit under new measurements.

## 3.1.3.3 Complete reference implementation

Run the [saved script](code/model_flexibility.py) from `docs/cv` with `python code/model_flexibility.py`. The checks ran with Python 3.13.11 and NumPy 2.3.5.

```python
"""Run the example for study unit 3.1.3."""

import numpy as np


def crease_signal(x):
    return 2 + 0.8 * x + 0.9 * x**2 - 0.35 * x**3


def fit_curve(x, y, degree, penalty=0.0):
    features = np.vander(x, N=degree + 1, increasing=True)
    if penalty > 0:
        # Add a cost for coefficient size while leaving the intercept free.
        penalty_rows = np.sqrt(penalty) * np.eye(degree + 1)[1:]
        features = np.vstack((features, penalty_rows))
        y = np.concatenate((y, np.zeros(degree)))
    return np.linalg.lstsq(features, y, rcond=None)[0]


def predict_curve(x, weights):
    return np.vander(x, N=len(weights), increasing=True) @ weights


def squared_error(prediction, target):
    return np.mean((prediction - target) ** 2)


def flexibility_demo():
    rng = np.random.default_rng(32)
    train_x = np.linspace(-1.0, 1.0, 15)
    validation_x = np.linspace(-0.98, 0.98, 100)
    train_y = crease_signal(train_x) + rng.normal(0, 0.18, size=train_x.size)
    validation_y = crease_signal(validation_x) + rng.normal(0, 0.18, size=validation_x.size)

    scores = []
    for degree, penalty in ((0, 0.0), (3, 0.0), (12, 0.0), (12, 0.05)):
        weights = fit_curve(train_x, train_y, degree, penalty)
        train_error = squared_error(predict_curve(train_x, weights), train_y)
        validation_error = squared_error(predict_curve(validation_x, weights), validation_y)
        scores.append((train_error, validation_error))
        print(f"degree {degree:2}, penalty {penalty:.2f}: "
              f"training MSE {train_error:.4f}, validation MSE {validation_error:.4f}")
    constant, cubic, flexible, regularized = scores
    assert constant[1] > cubic[1]
    assert flexible[0] < cubic[0] and flexible[1] > cubic[1]
    assert regularized[0] > flexible[0] and regularized[1] < flexible[1]


if __name__ == "__main__":
    flexibility_demo()
```

## 3.1.3.4 Try it yourself

Change one noisy training width by 0.5 mm. Which fit would you expect to change most? How could you check without using the final test set?

**Solution**

The unregularized degree-12 fit has the most freedom to follow the changed width. Hold the other observations and settings fixed, refit each model, and compare prediction changes on the same validation grid.

Continue to [3.1.4 The Bias–Variance Trade-Off](QA-3.1.4-bias-variance-trade-off.md).

## Sources

- Gareth James, Daniela Witten, Trevor Hastie, Robert Tibshirani, and Jonathan Taylor, [*An Introduction to Statistical Learning with Applications in Python*](https://link.springer.com/book/10.1007/978-3-031-38747-0), 2023, Chapters 2, 5, and 6. Covers supervised and unsupervised learning, squared-error bias and variance, resampling, and ridge regularization.

Verified on: 2026-12-15
