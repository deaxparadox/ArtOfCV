"""Run the example for study unit 3.1.5."""

import numpy as np


def confusion_matrix(actual, predicted, number_of_classes):
    matrix = np.zeros((number_of_classes, number_of_classes), dtype=int)
    np.add.at(matrix, (actual, predicted), 1)
    return matrix


def binary_metrics(matrix):
    tn, fp, fn, tp = matrix.ravel()
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    f1_denominator = 2 * tp + fp + fn
    f1 = 2 * tp / f1_denominator if f1_denominator else np.nan
    accuracy = (tn + tp) / matrix.sum() if matrix.sum() else np.nan
    false_positive_rate = fp / (fp + tn) if fp + tn else np.nan
    return accuracy, precision, recall, f1, false_positive_rate


def routing_demo():
    bins = np.array([0.9, 0.7, 0.4, 0.1])
    positive_scores = np.repeat(bins, [4, 4, 2, 0])
    negative_scores = np.repeat(bins, [2, 18, 80, 890])
    scores = np.concatenate((positive_scores, negative_scores))
    actual = np.repeat([1, 0], [len(positive_scores), len(negative_scores)])

    delta = positive_scores[:, None] - negative_scores[None, :]
    auc = np.mean((delta > 0) + 0.5 * (delta == 0))
    roc_points = []
    for threshold in (np.inf, 0.8, 0.5, 0.4, 0.1):
        matrix = confusion_matrix(actual, (scores >= threshold).astype(int), 2)
        accuracy, precision, recall, f1, false_positive_rate = binary_metrics(matrix)
        roc_points.append((false_positive_rate, recall))
        print(f"threshold {threshold:3.1f}: {matrix.tolist()}, "
              f"accuracy {accuracy:.3f}, precision {precision:.3f}, "
              f"recall {recall:.3f}, F1 {f1:.3f}, FPR {false_positive_rate:.4f}")
        if threshold == 0.5:
            np.testing.assert_array_equal(matrix, [[970, 20], [2, 8]])

    fpr, tpr = np.array(roc_points).T
    np.testing.assert_allclose(auc, np.trapezoid(tpr, fpr))
    print(f"ROC-AUC {auc:.4f}")


if __name__ == "__main__":
    routing_demo()
