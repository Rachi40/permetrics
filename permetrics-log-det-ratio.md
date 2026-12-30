Title: Compute the determinant-ratio indices from log determinants
Repository: thieu1995/permetrics, into master
Branch: fix/log-det-ratio-range

---

`DRI` and `LDRI` compute `det(T)` and `det(W)` separately and then divide. Each determinant is a product over all features, so with many features or small units it leaves the floating-point range even when the ratio is moderate:

```python
import numpy as np
from permetrics import ClusteringMetric

rng = np.random.default_rng(0)
labels = np.repeat([0, 1, 2], [334, 333, 333])
X = rng.normal(size=(1000, 150)) + 0.2 * labels[:, None]

cm = ClusteringMetric(X=X, y_pred=labels)
cm.DRI(), cm.LDRI()  # nan, nan
```

The correct values are 6.72 and 1905.1. The `nan` also comes back with `force_finite=True`. For small values the within-cluster determinant underflows to 0, so the matrix is taken for singular and the fallback is returned.

**Change**

Both indices now share a helper that takes the signs and logarithms of the determinants from `np.linalg.slogdet` and subtracts them. A singular within-cluster matrix still gives `finite_value` or the same `ValueError`, and results that were in range agree up to rounding.

**Tests**

- One dataset with 60 features gives the same `DRI` and `LDRI` in three units (factors 1e-6, 1 and 1e6), compared with the product of the eigenvalues of `W⁻¹T`. Two of the three fail without the change.
- Another test covers the singular case.
- The full suite passes on Python 3.8, 3.9, 3.11, 3.12, 3.13 and 3.14, and flake8 and `check_examples.py` pass.

Assisted by Claude Code
