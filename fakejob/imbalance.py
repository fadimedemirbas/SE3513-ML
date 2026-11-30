"""Resampling for the class-imbalance experiments (ml_lifecycle.ipynb).

`Resampled` wraps a classifier and resamples the *training* rows inside `fit()`, after
the TF-IDF features have been built. Inside a pipeline and cross-validation it
therefore only ever sees the training fold: the validation fold keeps its real
class balance, and no synthetic or copied posting can leak into it.

Methods (all balance the training fold to 1 fake : 1 real):
- "over":  random oversampling, fake rows are copied at random.
- "under": random undersampling, real rows are dropped at random.
- "smote": SMOTE, new fake rows on the line between a fake row and one of its
           k nearest fake neighbours (cosine distance on the TF-IDF features).
"""
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.neighbors import NearestNeighbors


def resample(X, y, method, random_state=0, k_neighbors=5):
    """Return (X, y) resampled to a 1:1 class balance."""
    rng = np.random.default_rng(random_state)
    y = np.asarray(y)
    X = sparse.csr_matrix(X)
    minority, majority = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if method == "under":
        keep = np.concatenate([minority, rng.choice(majority, len(minority), replace=False)])
        return X[keep], y[keep]
    n_new = len(majority) - len(minority)
    if method == "over":
        extra = rng.choice(minority, n_new, replace=True)
        rows = np.concatenate([np.arange(len(y)), extra])
        return X[rows], y[rows]
    if method == "smote":
        X_min = X[minority]
        nn = NearestNeighbors(n_neighbors=k_neighbors + 1, metric="cosine").fit(X_min)
        neighbours = nn.kneighbors(X_min, return_distance=False)[:, 1:]
        base = rng.integers(0, len(minority), n_new)
        partner = neighbours[base, rng.integers(0, k_neighbors, n_new)]
        gap = sparse.diags(rng.random(n_new))
        synthetic = X_min[base] + gap @ (X_min[partner] - X_min[base])
        return sparse.vstack([X, synthetic]).tocsr(), np.concatenate([y, np.ones(n_new, dtype=y.dtype)])
    raise ValueError(f"Unknown method: {method}")


class Resampled(ClassifierMixin, BaseEstimator):
    """Classifier that is fitted on a resampled copy of its training data."""

    def __init__(self, estimator, method="over", random_state=0):
        self.estimator = estimator
        self.method = method
        self.random_state = random_state

    def fit(self, X, y):
        X_res, y_res = resample(X, y, self.method, self.random_state)
        self.model_ = clone(self.estimator).fit(X_res, y_res)
        self.classes_ = self.model_.classes_
        self.n_train_rows_ = len(y_res)
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def decision_function(self, X):
        if hasattr(self.model_, "decision_function"):
            return self.model_.decision_function(X)
        return self.model_.predict_proba(X)[:, 1]
