Title: Honor `labels` in micro-averaged classification scores
Repository: thieu1995/permetrics, into master
Branch: fix/micro-labels

---

With `average="micro"`, the classification scores ignore the `labels` argument and always pool every class. For single-label data that means precision, recall and F1 all return the plain accuracy, whichever labels are selected. `macro`, `weighted` and `None` do use `labels`, and the PS, RS and F1S pages show the micro variant with `labels=[1, 2]`.

```python
from sklearn.metrics import precision_score
from permetrics import ClassificationMetric

y_true = [0, 1, 2, 0, 1, 2, 3, 3, 0, 1, 2, 0]
y_pred = [0, 2, 1, 0, 1, 2, 3, 1, 0, 1, 0, 2]

ClassificationMetric(y_true, y_pred).PS(labels=[1, 2], average="micro")  # 0.583, the accuracy
precision_score(y_true, y_pred, labels=[1, 2], average="micro")          # 0.429
```

This matters when one class is left out on purpose, for example a frequent "other" class that would otherwise dominate the score.

**Change**

- `_get_micro_stats` pools the one-vs-rest counts over the selected classes. Predictions and targets outside the selection still count as false positives and false negatives, as in scikit-learn. Without `labels` the counts are the same as before.
- An unknown label now raises the same `ValueError` as with the other averages.

**Tests**

New tests compare PS, RS, F1S, FBS and JSI with scikit-learn for one, two and all labels. They fail without the change when a subset is selected. The full suite passes on Python 3.8, 3.9, 3.11, 3.12, 3.13 and 3.14, and flake8 and `check_examples.py` pass.

Assisted by Claude Code
