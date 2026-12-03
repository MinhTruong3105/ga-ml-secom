from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer

from .correlation_filter import CorrelationFilter


class FeatureProcessor(BaseEstimator, TransformerMixin):
    """Median-impute originals, correlation-prune originals, then append indicators."""

    def __init__(self, use_missing_indicator: bool = True, correlation_threshold: float | None = None):
        self.use_missing_indicator = use_missing_indicator
        self.correlation_threshold = correlation_threshold

    def fit(self, X, y=None):
        frame = self._as_frame(X)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]
        self.indicator_indices_ = np.flatnonzero(frame.isna().any(axis=0).to_numpy()) if self.use_missing_indicator else np.array([], dtype=int)
        self.imputer_ = SimpleImputer(strategy="median", add_indicator=False, keep_empty_features=True)
        imputed = self.imputer_.fit_transform(frame)
        self.correlation_filter_ = CorrelationFilter(self.correlation_threshold).fit(imputed)
        self.original_keep_indices_ = self.correlation_filter_.get_support(indices=True)
        self.original_removed_indices_ = self.correlation_filter_.removed_indices_.copy()
        self.n_original_after_correlation_ = len(self.original_keep_indices_)
        self.n_missing_indicators_ = len(self.indicator_indices_)
        self.n_features_out_ = self.n_original_after_correlation_ + self.n_missing_indicators_
        original_names = self.feature_names_in_[self.original_keep_indices_].tolist()
        indicator_names = [f"missing_indicator__{self.feature_names_in_[i]}" for i in self.indicator_indices_]
        self.feature_names_out_ = np.asarray(original_names + indicator_names, dtype=object)
        return self

    def transform(self, X):
        frame = self._as_frame(X)
        if frame.shape[1] != self.n_features_in_:
            raise ValueError("Input feature count differs from fit data")
        frame.columns = self.feature_names_in_
        indicators = frame.iloc[:, self.indicator_indices_].isna().to_numpy(dtype=float)
        imputed = self.imputer_.transform(frame)
        originals = self.correlation_filter_.transform(imputed)
        if indicators.shape[1] == 0:
            return originals
        return np.hstack([originals, indicators])

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_.copy()

    @staticmethod
    def _as_frame(X):
        if isinstance(X, pd.DataFrame):
            return X.copy()
        array = np.asarray(X)
        return pd.DataFrame(array, columns=[f"x{i}" for i in range(array.shape[1])])
