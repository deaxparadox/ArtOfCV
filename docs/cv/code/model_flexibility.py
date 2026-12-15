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
