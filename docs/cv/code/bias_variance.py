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
