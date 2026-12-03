from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from src.ga_ml.data.split import make_inner_splits
from src.ga_ml.optimization.chromosome import Chromosome
from src.ga_ml.optimization.fitness import FitnessEvaluator, FitnessResult, chromosome_id
from src.ga_ml.optimization.genetic_algorithm import run_genetic_algorithm
from src.ga_ml.optimization.random_search import run_random_search


SEARCH_SPACE = {
    "missing_threshold": [None, 0.1, 0.2, 0.5, 0.7],
    "use_missing_indicator": [False, True],
    "scaler": [None, "standard", "robust"],
    "correlation_threshold": [None, 0.9, 0.95, 0.99],
    "log10_C": [-4.0, 3.0],
    "class_weight_fail": [1.0, 20.0],
    "decision_threshold": [0.1, 0.9],
}


class FakeEvaluator:
    def __init__(self):
        self.cache = {}
        self.total_requests = 0
        self.cache_hits = 0
        self.cache_misses = 0

    def evaluate(self, chromosome):
        self.total_requests += 1
        key = chromosome.normalized_key()
        if key in self.cache:
            self.cache_hits += 1
            return replace(self.cache[key], cache_hit=True, evaluation_seconds=0.0)
        self.cache_misses += 1
        fitness = 1.0 - abs(chromosome.decision_threshold - 0.4)
        result = FitnessResult(
            chromosome_id=chromosome_id(chromosome), chromosome=chromosome, fitness=fitness,
            mean_f2=fitness, mean_pr_auc=fitness, mean_recall=fitness, mean_precision=fitness,
            mean_f1=fitness, mean_balanced_accuracy=fitness, mean_roc_auc=fitness,
            mean_feature_count=10, mean_features_after_missing=10,
            mean_features_after_correlation=10, mean_missing_indicators=0,
            selected_feature_ratio=1.0, feature_penalty=0.0, evaluation_seconds=0.0,
            status="success", error_message="", convergence_warning_count=0,
        )
        self.cache[key] = result
        return result


class OptimizationTests(unittest.TestCase):
    def test_fitness_cache(self):
        rng = np.random.default_rng(2)
        X = pd.DataFrame(rng.normal(size=(60, 6)), columns=[f"f{i}" for i in range(6)])
        y = pd.Series([0] * 48 + [1] * 12)
        splits = make_inner_splits(y, 3, 42)
        evaluator = FitnessEvaluator(X, y, splits, {"max_iter": 500, "solver": "liblinear", "penalty": "l2"}, 0.0, -1.0, 42)
        chromosome = Chromosome(None, True, "robust", None, 0.0, 4.0, 0.5)
        first = evaluator.evaluate(chromosome)
        second = evaluator.evaluate(chromosome)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.assertEqual(evaluator.cache_misses, 1)
        self.assertEqual(evaluator.cache_hits, 1)
        self.assertEqual(evaluator.pipeline_fit_attempts, 3)

    def test_invalid_pipeline_returns_penalty_without_stopping(self):
        rng = np.random.default_rng(3)
        X = pd.DataFrame(rng.normal(size=(60, 6)), columns=[f"f{i}" for i in range(6)])
        y = pd.Series([0] * 48 + [1] * 12)
        evaluator = FitnessEvaluator(
            X,
            y,
            make_inner_splits(y, 3, 42),
            {"max_iter": 500, "solver": "liblinear", "penalty": "l2"},
            0.0,
            -1.0,
            42,
        )
        invalid = Chromosome(None, True, "unsupported", None, 0.0, 4.0, 0.5)
        result = evaluator.evaluate(invalid)
        self.assertEqual(result.status, "error")
        self.assertEqual(result.fitness, -1.0)
        self.assertIn("Unsupported scaler", result.error_message)

    def test_reproducible_ga_with_same_seed(self):
        cfg = {"population_size": 6, "generations": 3, "crossover_rate": 0.8, "mutation_rate": 0.2, "elite_size": 1, "tournament_size": 3, "early_stopping_patience": None}
        a = run_genetic_algorithm(FakeEvaluator(), SEARCH_SPACE, cfg, 42)
        b = run_genetic_algorithm(FakeEvaluator(), SEARCH_SPACE, cfg, 42)
        self.assertEqual(a.best_result.chromosome.normalized_key(), b.best_result.chromosome.normalized_key())
        pd.testing.assert_frame_equal(a.generation_history, b.generation_history)

    def test_random_search_matches_actual_budget(self):
        evaluator = FakeEvaluator()
        run_random_search(evaluator, SEARCH_SPACE, actual_evaluation_budget=9, seed=42)
        self.assertEqual(evaluator.cache_misses, 9)


if __name__ == "__main__":
    unittest.main()
