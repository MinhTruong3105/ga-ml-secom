from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import os
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd

from .optimization.chromosome import Chromosome, crossover, mutate, random_chromosome
from .optimization.genetic_algorithm import population_diversity
from .v2_engine import V2FitnessEvaluator, V2FitnessResult


def evaluate_population(evaluator, population, parallel=None):
    """Evaluate at chromosome level while returning results in population order."""
    parallel = parallel or {"enabled": False, "n_jobs": 1}
    if not parallel.get("enabled") or int(parallel.get("n_jobs", 1)) == 1:
        return [evaluator.evaluate(c) for c in population]
    requested = int(parallel.get("n_jobs", -1))
    workers = (os.cpu_count() or 1) if requested == -1 else max(1, requested)
    representatives, remaining, seen = [], [], set()
    for index, chromosome in enumerate(population):
        key = chromosome.normalized_key()[:-1]
        if key in seen:
            remaining.append((index, chromosome))
        else:
            seen.add(key); representatives.append((index, chromosome))
    ordered = [None] * len(population)
    limits = threadpool_limits(limits=1) if parallel.get("limit_blas_threads", True) else nullcontext()
    with limits:
        with ThreadPoolExecutor(max_workers=min(workers, len(representatives))) as pool:
            futures = [(index, pool.submit(evaluator.evaluate, chromosome)) for index, chromosome in representatives]
            for index, future in futures:
                ordered[index] = future.result()
    for index, chromosome in remaining:
        ordered[index] = evaluator.evaluate(chromosome)
    return ordered

@dataclass
class SearchResult:
    best_result: V2FitnessResult
    best_generation: int
    evaluation_history: pd.DataFrame
    generation_history: pd.DataFrame
    final_population: list[Chromosome]
    stopped_generation: int
    stop_reason: str


def _unique_candidate(candidate, seen, rng, space, rate, attempts):
    duplicate_attempts = 0
    while candidate.normalized_key() in seen and duplicate_attempts < attempts:
        candidate = mutate(candidate, rng, space, max(rate, .5)); duplicate_attempts += 1
    return candidate, duplicate_attempts


def run_ga_v2(evaluator: V2FitnessEvaluator, space: dict[str, Any], ga: dict[str, Any], seed: int,
              early: dict[str, Any], adaptive: dict[str, Any], duplicates: dict[str, Any],
              locked: dict[str, Any] | None = None, parallel: dict[str, Any] | None = None) -> SearchResult:
    rng = np.random.default_rng(seed); size, generations = int(ga["population_size"]), int(ga["generations"])
    locked = locked or {}
    def make():
        c = random_chromosome(rng, space)
        if locked:
            values = {**c.__dict__, **locked}; c = Chromosome(**values)
        return c
    population, seen = [], set()
    while len(population) < size:
        c = make()
        if duplicates.get("enabled", True):
            c, _ = _unique_candidate(c, seen, rng, space, float(ga["mutation_rate"]), int(duplicates.get("max_resample_attempts",20)))
        population.append(c); seen.add(c.normalized_key())
    eval_rows, gen_rows = [], []; best = None; best_generation = 0; stagnant = 0
    mutation_rate = float(adaptive.get("initial_rate", ga["mutation_rate"])) if adaptive.get("enabled") else float(ga["mutation_rate"])
    stop_reason = "max_generations"; stopped = generations-1
    for generation in range(generations):
        results = evaluate_population(evaluator, population, parallel)
        for i, result in enumerate(results): eval_rows.append({"generation": generation, "population_index": i, **result.to_record()})
        ranked = sorted(zip(population, results), key=lambda x: (-x[1].fitness, x[1].chromosome_id)); current = ranked[0][1]
        delta = float(early.get("min_delta", .001))
        if best is None or current.fitness > best.fitness + delta: best, best_generation, stagnant = current, generation, 0
        else: stagnant += 1
        unique_count, unique_ratio, distance = population_diversity(population, space)
        gen_rows.append({"generation": generation, "best_fitness": current.fitness, "mean_fitness": float(np.mean([r.fitness for r in results])), "median_fitness": float(np.median([r.fitness for r in results])), "std_fitness": float(np.std([r.fitness for r in results])), "worst_fitness": float(np.min([r.fitness for r in results])), "number_unique_chromosomes": unique_count, "population_diversity_unique_ratio": unique_ratio, "population_mean_normalized_gene_distance": distance, "duplicate_count": size-unique_count, "mutation_rate": mutation_rate, "best_chromosome_id": current.chromosome_id})
        if early.get("enabled") and stagnant >= int(early.get("patience",4)):
            stop_reason, stopped = "early_stopping", generation; break
        if generation == generations-1: break
        if adaptive.get("enabled"):
            if unique_ratio < float(adaptive.get("diversity_threshold",.5)) or stagnant >= int(adaptive.get("stagnation_generations",2)): mutation_rate = min(float(adaptive.get("max_rate",.5)), mutation_rate*1.25)
            else: mutation_rate = max(float(adaptive.get("min_rate",.1)), mutation_rate*.9)
        children = [x[0] for x in ranked[:int(ga["elite_size"])]]; generation_seen = {c.normalized_key() for c in children}
        while len(children) < size:
            indices = rng.integers(0, size, size=int(ga["tournament_size"])); pa = population[max(indices, key=lambda i: results[int(i)].fitness)]
            indices = rng.integers(0, size, size=int(ga["tournament_size"])); pb = population[max(indices, key=lambda i: results[int(i)].fitness)]
            ca, cb = crossover(pa,pb,rng,space) if rng.random() < float(ga["crossover_rate"]) else (pa,pb)
            for child in (ca,cb):
                child = mutate(child,rng,space,mutation_rate)
                if locked: child = Chromosome(**{**child.__dict__, **locked})
                if duplicates.get("enabled", True):
                    child, _ = _unique_candidate(child,generation_seen,rng,space,mutation_rate,int(duplicates.get("max_resample_attempts",20)))
                if locked: child = Chromosome(**{**child.__dict__, **locked})
                children.append(child); generation_seen.add(child.normalized_key())
                if len(children) == size: break
        population = children
    assert best is not None
    return SearchResult(best,best_generation,pd.DataFrame(eval_rows),pd.DataFrame(gen_rows),population,stopped,stop_reason)


def run_random_v2(evaluator, space, budget, seed, locked=None):
    rng=np.random.default_rng(seed); locked=locked or {}; rows=[]; best=None; keys=set(); attempts=0
    while len(keys)<budget:
        attempts+=1
        if attempts>budget*100: raise RuntimeError("random search could not satisfy unique budget")
        c=random_chromosome(rng,space)
        if locked: c=Chromosome(**{**c.__dict__,**locked})
        key=c.normalized_key()
        if key in keys: continue
        keys.add(key); result=evaluator.evaluate(c); rows.append({"generation":-1,"population_index":attempts-1,**result.to_record()})
        if best is None or result.fitness>best.fitness: best=result
    return SearchResult(best,-1,pd.DataFrame(rows),pd.DataFrame(),[], -1,"fixed_budget")


