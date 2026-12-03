from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class MissingRateFilter(BaseEstimator, TransformerMixin):
    """Drop columns whose training-fold missing rate exceeds a threshold."""

    def __init__(self, threshold: float | None = None):
        self.threshold = threshold

    def fit(self, X, y=None):
        frame = self._as_frame(X)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]
        self.missing_rates_ = frame.isna().mean().to_numpy(dtype=float)
        if self.threshold is None:
            self.support_mask_ = np.ones(self.n_features_in_, dtype=bool)
        else:
            if not 0 <= float(self.threshold) <= 1:
                raise ValueError("Missing threshold must be within [0, 1]")
            self.support_mask_ = self.missing_rates_ <= float(self.threshold)
        if not self.support_mask_.any():
            raise ValueError("MissingRateFilter removed every feature")
        self.kept_features_ = self.feature_names_in_[self.support_mask_].tolist()
        self.removed_features_ = self.feature_names_in_[~self.support_mask_].tolist()
        self.n_features_out_ = int(self.support_mask_.sum())
        return self

    def transform(self, X):
        frame = self._as_frame(X)
        if frame.shape[1] != self.n_features_in_:
            raise ValueError("Input feature count differs from fit data")
        frame.columns = self.feature_names_in_
        return frame.loc[:, self.kept_features_].copy()

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.kept_features_, dtype=object)

    @staticmethod
    def _as_frame(X):
        if isinstance(X, pd.DataFrame):
            return X.copy()
        array = np.asarray(X)
        return pd.DataFrame(array, columns=[f"x{i}" for i in range(array.shape[1])])
