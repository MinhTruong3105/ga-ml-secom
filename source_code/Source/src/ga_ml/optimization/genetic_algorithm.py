from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .chromosome import Chromosome, chromosome_distance, crossover, mutate, random_chromosome
from .fitness import FitnessEvaluator, FitnessResult


@dataclass
class GAResult:
    best_result: FitnessResult
    best_generation: int
    generation_history: pd.DataFrame
    evaluation_history: pd.DataFrame
    feature_count_history: pd.DataFrame
    final_population: list[Chromosome]


def run_genetic_algorithm(
    evaluator: FitnessEvaluator,
    search_space: dict[str, Any],
    ga_config: dict[str, Any],
    seed: int,
) -> GAResult:
    rng = np.random.default_rng(seed)
    population_size = int(ga_config["population_size"])
    generations = int(ga_config["generations"])
    population = [random_chromosome(rng, search_space) for _ in range(population_size)]
    evaluation_rows: list[dict] = []
    generation_rows: list[dict] = []
    feature_rows: list[dict] = []
    global_best: FitnessResult | None = None
    best_generation = 0
    no_improvement = 0

    for generation in range(generations):
        results = []
        hits_before = evaluator.cache_hits
        for index, chromosome in enumerate(population):
            result = evaluator.evaluate(chromosome)
            results.append(result)
            record = result.to_record()
            record.update({"method": "ga", "generation": generation, "population_index": index})
            evaluation_rows.append(record)

        ranked = sorted(zip(population, results), key=lambda item: item[1].fitness, reverse=True)
        current_best = ranked[0][1]
        if global_best is None or current_best.fitness > global_best.fitness + 1e-12:
            global_best = current_best
            best_generation = generation
            no_improvement = 0
        else:
            no_improvement += 1

        fitnesses = np.asarray([r.fitness for r in results], dtype=float)
        unique_count, unique_ratio, mean_distance = population_diversity(population, search_space)
        generation_rows.append(
            {
                "generation": generation,
                "best_fitness": float(np.max(fitnesses)),
                "mean_fitness": float(np.mean(fitnesses)),
                "median_fitness": float(np.median(fitnesses)),
                "std_fitness": float(np.std(fitnesses)),
                "worst_fitness": float(np.min(fitnesses)),
                "population_diversity_unique_ratio": unique_ratio,
                "population_mean_normalized_gene_distance": mean_distance,
                "cache_hit_count_generation": evaluator.cache_hits - hits_before,
                "number_unique_chromosomes": unique_count,
                "best_chromosome": str(current_best.chromosome.to_dict()),
                "best_chromosome_id": current_best.chromosome_id,
            }
        )
        successful_features = [r.mean_feature_count for r in results if r.status == "success"]
        feature_rows.append(
            {
                "generation": generation,
                "best_chromosome_feature_count": current_best.mean_feature_count,
                "mean_population_feature_count": float(np.mean(successful_features)) if successful_features else np.nan,
                "min_population_feature_count": float(np.min(successful_features)) if successful_features else np.nan,
                "max_population_feature_count": float(np.max(successful_features)) if successful_features else np.nan,
            }
        )

        patience = ga_config.get("early_stopping_patience")
        if generation == generations - 1 or (patience is not None and no_improvement >= int(patience)):
            break

        elites = [item[0] for item in ranked[: int(ga_config["elite_size"])]]
        children = elites.copy()
        while len(children) < population_size:
            parent_a = tournament_select(population, results, rng, int(ga_config["tournament_size"]))
            parent_b = tournament_select(population, results, rng, int(ga_config["tournament_size"]))
            if rng.random() < float(ga_config["crossover_rate"]):
                child_a, child_b = crossover(parent_a, parent_b, rng, search_space)
            else:
                child_a, child_b = parent_a, parent_b
            child_a = mutate(child_a, rng, search_space, float(ga_config["mutation_rate"]))
            child_b = mutate(child_b, rng, search_space, float(ga_config["mutation_rate"]))
            children.append(child_a)
            if len(children) < population_size:
                children.append(child_b)
        population = children

    assert global_best is not None
    return GAResult(
        best_result=global_best,
        best_generation=best_generation,
        generation_history=pd.DataFrame(generation_rows),
        evaluation_history=pd.DataFrame(evaluation_rows),
        feature_count_history=pd.DataFrame(feature_rows),
        final_population=population,
    )


def tournament_select(
    population: list[Chromosome],
    results: list[FitnessResult],
    rng: np.random.Generator,
    tournament_size: int,
) -> Chromosome:
    indices = rng.integers(0, len(population), size=tournament_size)
    best_index = max(indices, key=lambda idx: results[int(idx)].fitness)
    return population[int(best_index)]


def population_diversity(population: list[Chromosome], search_space: dict[str, Any]) -> tuple[int, float, float]:
    unique_count = len({c.normalized_key() for c in population})
    unique_ratio = unique_count / len(population)
    distances = [
        chromosome_distance(population[i], population[j], search_space)
        for i in range(len(population))
        for j in range(i + 1, len(population))
    ]
    mean_distance = float(np.mean(distances)) if distances else 0.0
    return unique_count, unique_ratio, mean_distance
