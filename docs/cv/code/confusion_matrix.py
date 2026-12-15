"""Run the example for study unit 3.1.6."""

import numpy as np


def confusion_matrix(actual, predicted, number_of_classes):
    matrix = np.zeros((number_of_classes, number_of_classes), dtype=int)
    np.add.at(matrix, (actual, predicted), 1)
    return matrix


def review_reasons_demo():
    # Illustrative counts for clear, tear, and crush at threshold 0.5.
    counts = np.array([[970, 12, 8], [1, 4, 1], [1, 1, 2]])
    actual_cells, predicted_cells = np.indices(counts.shape)
    actual = np.repeat(actual_cells.ravel(), counts.ravel())
    predicted = np.repeat(predicted_cells.ravel(), counts.ravel())
    matrix = confusion_matrix(actual, predicted, 3)
    binary = confusion_matrix((actual != 0).astype(int), (predicted != 0).astype(int), 2)
    np.testing.assert_array_equal(matrix, counts)
    np.testing.assert_array_equal(binary, [[970, 20], [2, 8]])
    tear_recall = matrix[1, 1] / matrix[1].sum()
    print(f"tear recall when predicting the damage type: {tear_recall:.1%}")


if __name__ == "__main__":
    review_reasons_demo()
