from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Greedy stable-order filter using absolute Pearson correlation."""

    def __init__(self, threshold: float | None = None):
        self.threshold = threshold

    def fit(self, X, y=None):
        array = np.asarray(X, dtype=float)
        if array.ndim != 2:
            raise ValueError("CorrelationFilter expects a 2D matrix")
        self.n_features_in_ = array.shape[1]
        if self.threshold is None:
            self.support_mask_ = np.ones(self.n_features_in_, dtype=bool)
        else:
            threshold = float(self.threshold)
            if not 0 < threshold <= 1:
                raise ValueError("Correlation threshold must be in (0, 1]")
            with np.errstate(invalid="ignore", divide="ignore"):
                corr = np.corrcoef(array, rowvar=False)
            corr = np.nan_to_num(np.abs(corr), nan=0.0, posinf=0.0, neginf=0.0)
            keep = np.ones(self.n_features_in_, dtype=bool)
            for later in range(1, self.n_features_in_):
                earlier_kept = np.flatnonzero(keep[:later])
                if earlier_kept.size and np.any(corr[earlier_kept, later] > threshold):
                    keep[later] = False
            self.support_mask_ = keep
        self.kept_indices_ = np.flatnonzero(self.support_mask_)
        self.removed_indices_ = np.flatnonzero(~self.support_mask_)
        self.n_features_out_ = len(self.kept_indices_)
        return self

    def transform(self, X):
        array = np.asarray(X, dtype=float)
        if array.shape[1] != self.n_features_in_:
            raise ValueError("Input feature count differs from fit data")
        return array[:, self.support_mask_]

    def get_support(self, indices: bool = False):
        return self.kept_indices_.copy() if indices else self.support_mask_.copy()
