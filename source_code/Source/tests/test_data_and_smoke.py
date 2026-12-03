from __future__ import annotations

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from src.ga_ml.data.loader import load_dataset
from src.ga_ml.data.split import make_inner_splits, make_outer_splits
from src.ga_ml.evaluation.experiment import run_experiment
from src.ga_ml.optimization.fitness import FitnessEvaluator


class DataAndSmokeTests(unittest.TestCase):
    def test_metadata_never_enters_model_and_outer_test_not_given_to_optimizer(self):
        bundle = load_dataset("data/processed/structurally_clean_data.csv", "label", ["sample_id", "timestamp"])
        self.assertNotIn("sample_id", bundle.X.columns)
        self.assertNotIn("timestamp", bundle.X.columns)
        self.assertNotIn("label", bundle.X.columns)
        train_idx, test_idx = make_outer_splits(bundle.y, "development", 42, 5, 0.2)[0]
        self.assertEqual(len(set(train_idx).intersection(test_idx)), 0)
        X_train = bundle.X.iloc[train_idx].reset_index(drop=True)
        y_train = bundle.y.iloc[train_idx].reset_index(drop=True)
        evaluator = FitnessEvaluator(X_train, y_train, make_inner_splits(y_train, 3, 42), {"max_iter": 100, "solver": "liblinear", "penalty": "l2"}, 0, -1, 42)
        self.assertEqual(evaluator.n_samples, len(train_idx))
        self.assertNotEqual(evaluator.n_samples, len(bundle.X))

    def test_development_smoke(self):
        rng = np.random.default_rng(42)
        n, p = 100, 474
        X = rng.normal(size=(n, p))
        X[rng.random(size=X.shape) < 0.03] = np.nan
        y = np.array([0] * 85 + [1] * 15)
        frame = pd.DataFrame(X, columns=[f"feature_{i:03d}" for i in range(p)])
        frame.insert(0, "label", y)
        frame.insert(0, "sample_id", np.arange(n))
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset_path = tmp_path / "smoke.csv"
            frame.to_csv(dataset_path, index=False)
            config = {
                "dataset_path": str(dataset_path), "target_column": "label", "excluded_columns": ["sample_id", "timestamp"],
                "mode": "development", "seeds": [42],
                "cv": {"outer_folds": 5, "inner_folds": 2, "development_test_size": 0.2, "shuffle": True},
                "ga": {"development": {"population_size": 4, "generations": 2, "crossover_rate": 0.8, "mutation_rate": 0.2, "elite_size": 1, "tournament_size": 2, "early_stopping_patience": None}},
                "search_space": SEARCH_SPACE,
                "fitness": {"primary_metric": "f2", "lambda_feature": 0.0, "invalid_fitness": -1.0},
                "model": {"type": "logistic_regression", "penalty": "l2", "solver": "liblinear", "max_iter": 300},
                "metrics": ["f2", "pr_auc"], "output_directory": str(tmp_path / "results")
            }
            artifacts = run_experiment(config)
            expected = [
                "baseline_outer_results.csv", "ga_outer_results.csv", "random_search_outer_results.csv",
                "comparison_summary.csv", "best_chromosomes.csv", "generation_history.csv",
                "chromosome_evaluations.csv", "feature_count_history.csv", "runtime_summary.csv",
                "cache_summary.csv", "experiment_config.json", "FIRST_GA_REPORT.md",
            ]
            for name in expected:
                self.assertTrue((artifacts.output_directory / name).exists(), name)
            cache = pd.read_csv(artifacts.output_directory / "cache_summary.csv")
            budgets = cache.set_index("method")["cache_misses_actual_pipeline_evaluations"]
            self.assertEqual(budgets["ga"], budgets["random_search"])
            evaluations = pd.read_csv(artifacts.output_directory / "chromosome_evaluations.csv")
            required_columns = {
                "run", "seed", "outer_fold", "generation", "chromosome_id", "fitness",
                "mean_f2", "mean_pr_auc", "mean_recall", "mean_precision",
                "mean_feature_count", "evaluation_seconds", "cache_hit", "status",
            }
            self.assertTrue(required_columns.issubset(evaluations.columns))


SEARCH_SPACE = {
    "missing_threshold": [None, 0.1, 0.2, 0.5, 0.7],
    "use_missing_indicator": [False, True],
    "scaler": [None, "standard", "robust"],
    "correlation_threshold": [None, 0.9, 0.95, 0.99],
    "log10_C": [-4.0, 3.0],
    "class_weight_fail": [1.0, 20.0],
    "decision_threshold": [0.1, 0.9],
}


if __name__ == "__main__":
    unittest.main()
