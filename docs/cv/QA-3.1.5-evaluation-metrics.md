# 3.1.5 Evaluation Metrics: Accuracy, Precision, Recall, F1, and ROC-AUC

Part of [3.1 Core Machine Learning Concepts](QA-3.1-core-ml-concepts.md). It follows [3.1.4 The Bias–Variance Trade-Off](QA-3.1.4-bias-variance-trade-off.md).

Return to the routing decision. In a hypothetical validation batch of 1,000 parcels, workers find 10 that need review. The detector emits a **score**, with larger values indicating stronger evidence for review. Flag a parcel when its score meets or exceeds a chosen **threshold**. The score only needs to order parcels for the calculations below. A score of 0.9 carries no promise of a 90% chance of damage.

| Score | Review actually needed | Clear |
| ---: | ---: | ---: |
| 0.9 | 4 | 2 |
| 0.7 | 4 | 18 |
| 0.4 | 2 | 80 |
| 0.1 | 0 | 890 |

Call `review needed` the **positive** class. At threshold 0.5, the first two rows are flagged. The detector catches 8 positives, called **true positives** (TP), misses 2, called **false negatives** (FN), and flags 20 clear parcels, called **false positives** (FP). It correctly passes 970 clear parcels, the **true negatives** (TN).

## 3.1.5.1 Counting errors at one threshold

**Accuracy** asks what fraction of all decisions were correct. Here `(TP + TN) / 1,000 = 97.8%`. A system that clears every parcel would get 99% accuracy while catching zero damaged labels. The more informative denominator depends on whose question we are answering. The worker asks how many of the 28 flagged parcels actually needed review. **Precision** answers `TP / (TP + FP) = 8 / 28 ≈ 28.6%`. The dock supervisor asks how many of the 10 damaged labels got caught. **Recall** answers `TP / (TP + FN) = 8 / 10 = 80%`.

**F1** is the harmonic mean of precision and recall. For positive precision `p` and recall `r` it is `2pr / (p + r)`, which leans toward the smaller of the two. It is equivalently `2TP / (2TP + FP + FN)` and is about 0.421 for this batch at threshold 0.5. It balances the two rates without encoding the dock's actual costs. If no parcel is flagged, precision has no denominator. The companion script reports an undefined ratio as `NaN` and computes F1 from the counts, so an all-clear policy with missed positives still has F1 of zero.

At threshold 0.8, only the highest-scoring group is flagged. Precision rises to `4 / 6 ≈ 66.7%`, recall falls to 40%, and F1 rises to 0.500. This batch can therefore favor the higher threshold on both accuracy and F1 while a supervisor who prioritizes missed damage may choose the lower threshold. Precision also depends on how common damaged labels are. A detector with similar behavior on positives and negatives can send a queue with a different mix of cases when it moves to a warehouse with a different damage rate.

## 3.1.5.2 Measuring the ranking across thresholds

We can evaluate how well the scores order parcels across thresholds. For each threshold, place the **false positive rate** `FP / (FP + TN)` on the horizontal axis and the **true positive rate**, another name for recall, on the vertical axis. Sweeping thresholds gives the **receiver operating characteristic** (ROC) curve. Above all scores the point is `(0, 0)`. Threshold 0.8 gives about `(0.0020, 0.40)`, threshold 0.5 gives about `(0.0202, 0.80)`, and accepting every score gets to `(1, 1)`.

**ROC-AUC**, the area under that curve, is 0.9830 for these fabricated scores. One way to calculate it is to compare every positive score with every negative score. Award one point when the positive is higher and half a point on a tie. Each of the four positives at 0.9 beats 988 negatives and ties two, for 989 points apiece. After including the remaining positives, the script divides 9,732 points by 9,900 pairs. This measures ranking across thresholds. It leaves the review queue size unanswered. For the dock that means inspecting precision, recall, and case counts at an operating threshold even when the ranking score looks strong.

## 3.1.5.3 Complete reference implementation

Run the [saved script](code/evaluation_metrics.py) from `docs/cv` with `python code/evaluation_metrics.py`. The checks ran with Python 3.13.11 and NumPy 2.3.5.

```python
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
```

## 3.1.5.4 Try it yourself

Suppose an unnecessary review costs 1 unit and a missed damaged label costs 20 units. Compare thresholds 0.8 and 0.5. If staff can handle at most 25 of the 1,000 parcels, which threshold is feasible on this batch?

**Solution**

At 0.8 the cost is 2 + 6 × 20 = 122 and there are six reviews. At 0.5 the cost is 20 + 2 × 20 = 60 and there are 28 reviews. Only 0.8 fits the stated capacity among those two choices.

Continue to [3.1.6 Reading a Confusion Matrix](QA-3.1.6-reading-a-confusion-matrix.md).

## Sources

- Scikit-learn, [*Metrics and scoring: quantifying the quality of predictions*](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics), classification metrics section. Supports the definitions of accuracy, precision, recall, F1, the ROC curve, and confusion matrix axes.

Verified on: 2026-12-15
