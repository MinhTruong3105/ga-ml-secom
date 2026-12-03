from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.ga_ml.optimization.chromosome import Chromosome
from src.ga_ml.preprocessing.correlation_filter import CorrelationFilter
from src.ga_ml.preprocessing.missing_filter import MissingRateFilter
from src.ga_ml.preprocessing.pipeline_builder import build_baseline_pipeline, build_pipeline, feature_counts_from_fitted_pipeline


class PreprocessingTests(unittest.TestCase):
    def test_missing_filter_is_not_refit_on_test(self):
        train = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0], "b": [1.0, 2.0, 3.0, 4.0]})
        test = pd.DataFrame({"a": [np.nan, np.nan], "b": [5.0, 6.0]})
        transformer = MissingRateFilter(0.40).fit(train)
        transformed = transformer.transform(test)
        self.assertEqual(transformed.columns.tolist(), ["a", "b"])
        self.assertEqual(transformer.missing_rates_.tolist(), [0.25, 0.0])

    def test_correlation_filter_is_not_refit_on_test(self):
        train = np.array([[1, 1], [2, 2], [3, 3], [4, 4]], dtype=float)
        test = np.array([[1, 9], [2, 1]], dtype=float)
        transformer = CorrelationFilter(0.90).fit(train)
        transformed = transformer.transform(test)
        self.assertEqual(transformed.shape[1], 1)
        self.assertEqual(transformer.kept_indices_.tolist(), [0])

    def test_pipeline_builder_and_indicator_preservation(self):
        X = pd.DataFrame(
            {
                "a": [1, 2, np.nan, 4, 5, 6, 7, 8],
                "b": [1, 2, 3, 4, 5, 6, 7, 8],
                "c": [2, 4, 6, 8, 10, 12, 14, 16],
            },
            dtype=float,
        )
        y = pd.Series([0, 0, 0, 0, 1, 0, 1, 0])
        chromosome = Chromosome(None, True, "robust", 0.95, 0.0, 2.0, 0.5)
        pipeline = build_pipeline(chromosome, {"max_iter": 500, "solver": "liblinear", "penalty": "l2"}, 42)
        pipeline.fit(X, y)
        counts = feature_counts_from_fitted_pipeline(pipeline)
        self.assertEqual(counts["n_features_input"], 3)
        self.assertEqual(counts["n_features_after_missing_filter"], 3)
        self.assertEqual(counts["n_features_after_correlation_filter"], 1)
        self.assertEqual(counts["n_missing_indicators"], 1)
        self.assertEqual(counts["n_features_to_model"], 2)

    def test_fixed_baseline_contract(self):
        pipeline, chromosome = build_baseline_pipeline(
            {"max_iter": 2000, "solver": "liblinear", "penalty": "l2"}, 42
        )
        self.assertEqual(chromosome.missing_threshold, 0.40)
        self.assertTrue(chromosome.use_missing_indicator)
        self.assertEqual(chromosome.scaler, "robust")
        self.assertIsNone(chromosome.correlation_threshold)
        self.assertEqual(chromosome.C, 1.0)
        self.assertEqual(chromosome.decision_threshold, 0.5)
        model = pipeline.named_steps["model"]
        self.assertEqual(model.class_weight, "balanced")
        self.assertEqual(model.l1_ratio, 0.0)
        self.assertEqual(model.solver, "liblinear")
        self.assertEqual(model.max_iter, 2000)


if __name__ == "__main__":
    unittest.main()
