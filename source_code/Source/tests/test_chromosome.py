from __future__ import annotations

import json
import unittest

import numpy as np

from src.ga_ml.optimization.chromosome import Chromosome, crossover, mutate, random_chromosome


SEARCH_SPACE = {
    "missing_threshold": [None, 0.1, 0.2, 0.5, 0.7],
    "use_missing_indicator": [False, True],
    "scaler": [None, "standard", "robust"],
    "correlation_threshold": [None, 0.9, 0.95, 0.99],
    "log10_C": [-4.0, 3.0],
    "class_weight_fail": [1.0, 20.0],
    "decision_threshold": [0.1, 0.9],
}


class ChromosomeTests(unittest.TestCase):
    def test_encode_decode_round_trip(self):
        original = Chromosome(0.2, True, "robust", 0.95, -1.2, 8.5, 0.31)
        encoded = json.loads(json.dumps(original.to_dict()))
        decoded = Chromosome.from_dict(encoded)
        self.assertEqual(original, decoded)
        self.assertAlmostEqual(decoded.C, 10**-1.2)

    def test_mutation_always_valid(self):
        rng = np.random.default_rng(42)
        chromosome = random_chromosome(rng, SEARCH_SPACE)
        for _ in range(100):
            chromosome = mutate(chromosome, rng, SEARCH_SPACE, mutation_rate=0.8)
            chromosome.validate(SEARCH_SPACE)

    def test_crossover_always_valid(self):
        rng = np.random.default_rng(43)
        for _ in range(100):
            a = random_chromosome(rng, SEARCH_SPACE)
            b = random_chromosome(rng, SEARCH_SPACE)
            child_a, child_b = crossover(a, b, rng, SEARCH_SPACE)
            child_a.validate(SEARCH_SPACE)
            child_b.validate(SEARCH_SPACE)


if __name__ == "__main__":
    unittest.main()
