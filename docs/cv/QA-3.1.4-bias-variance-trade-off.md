# 3.1.4 The Bias–Variance Trade-Off

Part of [3.1 Core Machine Learning Concepts](QA-3.1-core-ml-concepts.md). It follows [3.1.3 Overfitting, Underfitting, and Regularization](QA-3.1.3-overfitting-underfitting-and-regularization.md).

Take one crease feature value, say `x = 0.5`. If we repeated the inspection experiment with new measurements at the same 15 training locations, each fitted model would make a slightly different prediction at `0.5`. This gives us two questions. Where is the average of those predictions relative to the true mean width? How spread out are the individual predictions around that average?

The signed difference between the average prediction and the true mean is **statistical bias**. A model that predicts 2.2 mm on average when the true mean is 2.6 mm has bias −0.4 mm at that feature value. The **variance** is the mean squared deviation of a fitted prediction from the average prediction, across repeated training samples. The degree-zero model changes little with new measurements, but its constant prediction cannot follow the curve. The degree-12 unpenalized fit can follow the average curve and still swing sharply when individual measurements change.

## 3.1.4.1 Where squared error comes from

To account for the error in squared units, write a fresh measurement as `Y = m(x) + ε`. Here `m(x)` is the true mean width at feature value `x`, and `ε` is independent measurement noise with mean zero and variance `σ²`. Let `f_D(x)` be the fitted prediction from training data `D` and `μ(x)` its mean over repeated draws of `D`. Decompose the prediction error as follows:

```text
f_D(x) - Y = [f_D(x) - mu(x)] + [mu(x) - m(x)] - eps

expected squared error =
    prediction variance + squared bias + noise variance
```

The first bracket averages to zero across training samples. The fresh noise also averages to zero and is independent of the fit. When we square the sum and take the expectation, those properties cancel the cross terms. The three remaining squared terms say how much the fit moves, how far its average misses the relationship, and how much a fresh measurement varies even at fixed `x`. That last term is an error floor for predicting a fresh measurement from this feature under this noise model. This decomposition is for squared error. It does not give a decomposition of a classifier's F1 or recall.

## 3.1.4.2 Measuring the terms in repeated fits

In the experiment, the training feature values stay fixed and only the observed widths change. Each of the 400 fits predicts on the same 100 probe values. Stack the predictions with one row per fit so `predictions.mean(axis=0)` averages each probe separately, then compute the squared biases and variances at each probe before averaging them across the grid. Taking the mean signed bias first could hide opposite errors at different inputs.

| Fit | Estimated squared bias | Estimated variance | Estimated expected MSE on noisy widths |
| --- | ---: | ---: | ---: |
| Constant | 0.1898 | 0.0021 | 0.2243 |
| Cubic | 0.0000 | 0.0071 | 0.0395 |
| Degree 12 | 0.0001 | 0.1595 | 0.1920 |
| Degree 12 with penalty 0.05 | 0.0006 | 0.0084 | 0.0413 |

The noise variance added to the last column is `0.18² = 0.0324`. The cubic matches the form of the simulator's true curve, so its estimated squared bias rounds to zero. The unpenalized degree-12 fit adds considerable variance for little change in bias. The penalty gives up some flexibility and sharply reduces that variance. More data or a better feature can change the trade-off. Since the true mean width is unavailable in a real warehouse, the table is possible only because the experiment defines it. In practice, independent validation and retraining on varied samples help diagnose where errors are coming from.

For routing parcels, the important decision is still whether to send a photo to a worker. Errors in that decision have different consequences, so the next experiment counts each kind separately.

## 3.1.4.3 Complete reference implementation

Run the [saved script](code/bias_variance.py) from `docs/cv` with `python code/bias_variance.py`. The checks ran with Python 3.13.11 and NumPy 2.3.5.

```python
"""Run the example for study unit 3.1.4."""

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


def bias_variance_demo():
    rng = np.random.default_rng(33)
    train_x = np.linspace(-1.0, 1.0, 15)
    probe_x = np.linspace(-0.98, 0.98, 100)
    signal = crease_signal(probe_x)
    noise_sd = 0.18
    observed = crease_signal(train_x) + rng.normal(0, noise_sd, size=(400, len(train_x)))
    fresh_noise = rng.normal(0, noise_sd, size=(400, len(probe_x)))

    for degree, penalty in ((0, 0.0), (3, 0.0), (12, 0.0), (12, 0.05)):
        predictions = np.array([
            predict_curve(probe_x, fit_curve(train_x, sample, degree, penalty))
            for sample in observed
        ])
        average = predictions.mean(axis=0)
        bias_squared = squared_error(average, signal)
        variance = predictions.var(axis=0).mean()
        clean_error = squared_error(predictions, signal)
        np.testing.assert_allclose(clean_error, bias_squared + variance, atol=1e-12)
        noisy_error = squared_error(predictions, signal + fresh_noise)
        expected_error = bias_squared + variance + noise_sd**2
        assert abs(noisy_error - expected_error) < 0.005
        print(f"degree {degree:2}, penalty {penalty:.2f}: "
              f"bias² {bias_squared:.4f}, variance {variance:.4f}, "
              f"expected noisy MSE {expected_error:.4f}")


if __name__ == "__main__":
    bias_variance_demo()
```

## 3.1.4.4 Try it yourself

Keep the training measurements just as noisy, but replace the fresh target in the evaluation with the simulator’s exact mean width. Which term disappears? Should the repeated fits change?

**Solution**

The fresh-measurement noise term disappears from the evaluation error. The fitted models still saw noisy training measurements, so their predictions and variance stay the same.

Continue to [3.1.5 Evaluation Metrics: Accuracy, Precision, Recall, F1, and ROC-AUC](QA-3.1.5-evaluation-metrics.md).

## Sources

- Gareth James, Daniela Witten, Trevor Hastie, Robert Tibshirani, and Jonathan Taylor, [*An Introduction to Statistical Learning with Applications in Python*](https://link.springer.com/book/10.1007/978-3-031-38747-0), 2023, Chapters 2, 5, and 6. Covers supervised and unsupervised learning, squared-error bias and variance, resampling, and ridge regularization.

Verified on: 2026-12-15
