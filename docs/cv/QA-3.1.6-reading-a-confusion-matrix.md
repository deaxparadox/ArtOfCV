# 3.1.6 Reading a Confusion Matrix

Part of [3.1 Core Machine Learning Concepts](QA-3.1-core-ml-concepts.md). It follows [3.1.5 Evaluation Metrics: Accuracy, Precision, Recall, F1, and ROC-AUC](QA-3.1.5-evaluation-metrics.md).

A **confusion matrix** puts the counts behind a classifier's decisions on one grid. This page uses measured verdicts as rows and predicted decisions as columns. Always read the axis labels first, since some reports reverse that convention. At threshold 0.5 the binary matrix is:

| Actual \ Predicted | Clear | Review |
| --- | ---: | ---: |
| Clear | 970 | 20 |
| Review needed | 2 | 8 |

Read across the actual review row to see where the 10 damaged labels went. Of them, 2 passed through to the scanner and 8 reached the worker. Read down the predicted review column to see what makes up the worker's queue. Of its 28 parcels, 20 were clear and 8 needed review. The two reads share the cell containing 8. Dividing by the row total gives recall, and dividing by the column total gives precision.

## 3.1.6.1 Putting each decision in a cell

To build the matrix, encode clear as 0 and review as 1. For each pair of a true label and a predicted label increment one cell. The first correctly flagged parcel increments row 1, column 1 from 0 to 1. The next increments that same cell to 2. In the complete implementation, `np.add.at` applies each increment even when several observations target the same cell. This fragment assumes integer arrays `actual` and `predicted` of equal length.

```python
matrix = np.zeros((2, 2), dtype=int)
np.add.at(matrix, (actual, predicted), 1)
tn, fp, fn, tp = matrix.ravel()
```

The array's order matters. With this row convention and `[clear, review]` as the label order, flattening row by row gives `TN, FP, FN, TP`. Keep raw counts when reviewing operational costs. Row-normalized percentages help compare how each actual class was handled, especially when the class sizes differ.

## 3.1.6.2 Distinguishing a missed alert from a wrong reason

Now suppose the reviewer queue needs a reason code for each parcel, either tear or crush. An illustrative breakdown preserves the same 1,000 routing outcomes:

| Actual \ Predicted | Clear | Tear | Crush |
| --- | ---: | ---: | ---: |
| Clear | 970 | 12 | 8 |
| Tear | 1 | 4 | 1 |
| Crush | 1 | 1 | 2 |

There are six real tears. Four receive the right reason code, one is mistaken for a crush, and one is cleared. So tear recall for the reason code is `4 / 6`, while five of six tears still reach the reviewer. The two off-diagonal cells between tear and crush count as mistakes for assigning reasons and as correct alerts for binary routing. Collapsing the two damage rows and the two damage columns reproduces the binary matrix. This tells the team which confusion changes the product outcome. With only six tears, one case changes the reported tear recall by nearly 17 percentage points, so the support count belongs beside the rate.

The split tells the team whether the result speaks to unseen parcels. The confusion matrix shows which mistakes reach the scanner and which go to the reviewer.

## 3.1.6.3 Complete reference implementation

Run the [saved script](code/confusion_matrix.py) from `docs/cv` with `python code/confusion_matrix.py`. The checks ran with Python 3.13.11 and NumPy 2.3.5.

```python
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
```

## 3.1.6.4 Try it yourself

Use the three-class matrix to compute precision and recall for the crush reason code. How many actual crushes were still routed to review?

**Solution**

The crush column contains 11 predictions, of which two are correct, so precision is 2 / 11. The crush row contains four actual crushes, so recall is 2 / 4. Three actual crushes reached review, including the one labeled as a tear.

## Sources

- Scikit-learn, [*Metrics and scoring: quantifying the quality of predictions*](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics), classification metrics section. Supports the definitions of accuracy, precision, recall, F1, the ROC curve, and confusion matrix axes.

Verified on: 2026-12-15
