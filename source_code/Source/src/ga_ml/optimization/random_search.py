from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .chromosome import random_chromosome
from .fitness import FitnessEvaluator, FitnessResult


@dataclass
class RandomSearchResult:
    best_result: FitnessResult
    evaluation_history: pd.DataFrame


def run_random_search(
    evaluator: FitnessEvaluator,
    search_space: dict[str, Any],
    actual_evaluation_budget: int,
    seed: int,
) -> RandomSearchResult:
    if actual_evaluation_budget <= 0:
        raise ValueError("Random Search budget must be positive")
    rng = np.random.default_rng(seed)
    rows = []
    best: FitnessResult | None = None
    attempts = 0
    max_attempts = max(100, actual_evaluation_budget * 20)
    while evaluator.cache_misses < actual_evaluation_budget:
        attempts += 1
        if attempts > max_attempts:
            raise RuntimeError("Could not obtain the required number of unique Random Search evaluations")
        chromosome = random_chromosome(rng, search_space)
        result = evaluator.evaluate(chromosome)
        record = result.to_record()
        record.update({"method": "random_search", "generation": -1, "population_index": attempts - 1})
        rows.append(record)
        if best is None or result.fitness > best.fitness:
            best = result
    assert best is not None
    return RandomSearchResult(best_result=best, evaluation_history=pd.DataFrame(rows))
