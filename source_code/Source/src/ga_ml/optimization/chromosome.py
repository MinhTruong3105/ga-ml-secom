from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Chromosome:
    missing_threshold: float | None
    use_missing_indicator: bool
    scaler: str | None
    correlation_threshold: float | None
    log10_C: float
    class_weight_fail: float
    decision_threshold: float

    @property
    def C(self) -> float:
        return 10.0 ** float(self.log10_C)

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        values["C"] = self.C
        return values

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "Chromosome":
        accepted = {k: values[k] for k in cls.__dataclass_fields__ if k in values}
        return cls(**accepted)

    def normalized_key(self) -> tuple:
        return (
            _normal_optional_float(self.missing_threshold),
            bool(self.use_missing_indicator),
            self.scaler or "none",
            _normal_optional_float(self.correlation_threshold),
            round(float(self.log10_C), 8),
            round(float(self.class_weight_fail), 8),
            round(float(self.decision_threshold), 8),
        )

    def validate(self, search_space: dict[str, Any]) -> None:
        if self.missing_threshold not in search_space["missing_threshold"]:
            raise ValueError("Invalid missing_threshold")
        if self.use_missing_indicator not in search_space["use_missing_indicator"]:
            raise ValueError("Invalid use_missing_indicator")
        if self.scaler not in search_space["scaler"]:
            raise ValueError("Invalid scaler")
        if self.correlation_threshold not in search_space["correlation_threshold"]:
            raise ValueError("Invalid correlation_threshold")
        _validate_range(self.log10_C, search_space["log10_C"], "log10_C")
        _validate_range(self.class_weight_fail, search_space["class_weight_fail"], "class_weight_fail")
        _validate_range(self.decision_threshold, search_space["decision_threshold"], "decision_threshold")


def random_chromosome(rng: np.random.Generator, search_space: dict[str, Any]) -> Chromosome:
    return Chromosome(
        missing_threshold=_choice(rng, search_space["missing_threshold"]),
        use_missing_indicator=bool(_choice(rng, search_space["use_missing_indicator"])),
        scaler=_choice(rng, search_space["scaler"]),
        correlation_threshold=_choice(rng, search_space["correlation_threshold"]),
        log10_C=float(rng.uniform(*search_space["log10_C"])),
        class_weight_fail=float(rng.uniform(*search_space["class_weight_fail"])),
        decision_threshold=float(rng.uniform(*search_space["decision_threshold"])),
    )


def mutate(
    chromosome: Chromosome,
    rng: np.random.Generator,
    search_space: dict[str, Any],
    mutation_rate: float,
) -> Chromosome:
    values = asdict(chromosome)
    for gene in ("missing_threshold", "use_missing_indicator", "scaler", "correlation_threshold"):
        if rng.random() < mutation_rate:
            values[gene] = _different_choice(rng, search_space[gene], values[gene])
    continuous = {
        "log10_C": 0.75,
        "class_weight_fail": 2.0,
        "decision_threshold": 0.10,
    }
    for gene, scale in continuous.items():
        if rng.random() < mutation_rate:
            low, high = search_space[gene]
            values[gene] = float(np.clip(values[gene] + rng.normal(0, scale), low, high))
    result = Chromosome(**values)
    result.validate(search_space)
    return result


def crossover(
    parent_a: Chromosome,
    parent_b: Chromosome,
    rng: np.random.Generator,
    search_space: dict[str, Any],
) -> tuple[Chromosome, Chromosome]:
    a, b = asdict(parent_a), asdict(parent_b)
    for gene in ("missing_threshold", "use_missing_indicator", "scaler", "correlation_threshold"):
        if rng.random() < 0.5:
            a[gene], b[gene] = b[gene], a[gene]
    for gene in ("log10_C", "class_weight_fail", "decision_threshold"):
        alpha = rng.random()
        av, bv = a[gene], b[gene]
        a[gene] = alpha * av + (1 - alpha) * bv
        b[gene] = alpha * bv + (1 - alpha) * av
        low, high = search_space[gene]
        a[gene] = float(np.clip(a[gene], low, high))
        b[gene] = float(np.clip(b[gene], low, high))
    child_a, child_b = Chromosome(**a), Chromosome(**b)
    child_a.validate(search_space)
    child_b.validate(search_space)
    return child_a, child_b


def chromosome_distance(a: Chromosome, b: Chromosome, search_space: dict[str, Any]) -> float:
    distances = []
    for gene in ("missing_threshold", "use_missing_indicator", "scaler", "correlation_threshold"):
        distances.append(float(getattr(a, gene) != getattr(b, gene)))
    for gene in ("log10_C", "class_weight_fail", "decision_threshold"):
        low, high = search_space[gene]
        distances.append(abs(getattr(a, gene) - getattr(b, gene)) / (high - low))
    return float(np.mean(distances))


def _choice(rng, values):
    return values[int(rng.integers(0, len(values)))]


def _different_choice(rng, values, current):
    alternatives = [v for v in values if v != current]
    return _choice(rng, alternatives) if alternatives else current


def _normal_optional_float(value):
    return None if value is None else round(float(value), 8)


def _validate_range(value, bounds, name):
    low, high = bounds
    if not low <= float(value) <= high:
        raise ValueError(f"{name} must be in [{low}, {high}]")
