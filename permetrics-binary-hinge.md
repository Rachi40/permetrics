Title: Score binary hinge loss from signed decision values
Repository: thieu1995/permetrics, into master
Branch: fix/binary-hinge-decision-scores

---

For a binary problem, `HGL` treats a vector of scores as probabilities and builds the class scores `[1 - s, s]`. The HGL page asks for decision values instead ("raw distances from the hyperplane") and warns against probabilities, so its own first example is scored with the wrong margin, `2 * s - 1` instead of `s`:

```python
from sklearn.metrics import hinge_loss
from permetrics import ClassificationMetric

y = [0, 1, 1, 0]
s = [-1.5, 0.2, 1.1, -0.8]

ClassificationMetric(y, s).HGL()  # 0.4
hinge_loss(y, s)                  # 0.25
```

It goes wrong in both directions. With `[-1.5, 2.2, 1.1, -0.8]` the loss is 0.0, although -0.8 is inside the margin and scikit-learn returns 0.05.

**Change**

A vector of floating-point scores for two classes is now compared with a score of 0 for the first class, which gives the usual `max(0, 1 - y * s)`. Matrices with one column per class and hard integer labels are scored as before. The docstring and the HGL page describe both inputs.

Saved binary `HGL` values from score vectors will change.

**Tests**

A new test compares the loss with scikit-learn for the labels 0/1, -1/1 and strings, with the data in the constructor and in the call. It fails without the change. The full suite passes on Python 3.8, 3.9, 3.11, 3.12, 3.13 and 3.14, and flake8 and `check_examples.py` pass.

Assisted by Claude Code
