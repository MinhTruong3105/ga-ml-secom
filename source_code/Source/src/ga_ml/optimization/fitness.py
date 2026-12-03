from __future__ import annotations

import hashlib
import json
import time
import warnings
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from ..evaluation.metrics import binary_metrics
from ..preprocessing.pipeline_builder import build_pipeline, feature_counts_from_fitted_pipeline
from .chromosome import Chromosome


@dataclass(frozen=True)
class FitnessResult:
    chromosome_id: str
    chromosome: Chromosome
    fitness: float
    mean_f2: float
    mean_pr_auc: float
    mean_recall: float
    mean_precision: float
    mean_f1: float
    mean_balanced_accuracy: float
    mean_roc_auc: float
    mean_feature_count: float
    mean_features_after_missing: float
    mean_features_after_correlation: float
    mean_missing_indicators: float
    selected_feature_ratio: float
    feature_penalty: float
    evaluation_seconds: float
    status: str
    error_message: str
    convergence_warning_count: int
    cache_hit: bool = False

    def to_record(self) -> dict[str, Any]:
        record = asdict(self)
        chromosome = record.pop("chromosome")
        record.update(chromosome)
        record["C"] = self.chromosome.C
        return record


class FitnessEvaluator:
    def __init__(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        inner_splits: list[tuple[np.ndarray, np.ndarray]],
        model_config: dict[str, Any],
        lambda_feature: float,
        invalid_fitness: float,
        seed: int,
    ):
        self.X = X.reset_index(drop=True)
        self.y = y.reset_index(drop=True)
        self.inner_splits = inner_splits
        self.model_config = model_config
        self.lambda_feature = float(lambda_feature)
        self.invalid_fitness = float(invalid_fitness)
        self.seed = int(seed)
        self.cache: dict[tuple, FitnessResult] = {}
        self.total_requests = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.pipeline_fit_attempts = 0

    @property
    def n_samples(self) -> int:
        return len(self.X)

    def evaluate(self, chromosome: Chromosome) -> FitnessResult:
        self.total_requests += 1
        key = chromosome.normalized_key()
        if key in self.cache:
            self.cache_hits += 1
            return replace(self.cache[key], cache_hit=True, evaluation_seconds=0.0)
        self.cache_misses += 1
        started = time.perf_counter()
        fold_records = []
        convergence_warning_count = 0
        try:
            for fold_index, (train_idx, valid_idx) in enumerate(self.inner_splits):
                y_train = self.y.iloc[train_idx]
                y_valid = self.y.iloc[valid_idx]
                if y_train.nunique() < 2 or y_valid.nunique() < 2:
                    raise ValueError(f"Inner fold {fold_index} does not contain both classes")
                pipeline = build_pipeline(
                    chromosome,
                    model_config=self.model_config,
                    random_state=self.seed + fold_index,
                )
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    self.pipeline_fit_attempts += 1
                    pipeline.fit(self.X.iloc[train_idx], y_train)
                convergence_warning_count += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
                probabilities = pipeline.predict_proba(self.X.iloc[valid_idx])[:, 1]
                metrics = binary_metrics(y_valid, probabilities, chromosome.decision_threshold)
                metrics.update(feature_counts_from_fitted_pipeline(pipeline))
                fold_records.append(metrics)
            fold_df = pd.DataFrame(fold_records)
            means = fold_df.mean(numeric_only=True)
            mean_feature_count = float(means["n_features_to_model"])
            selected_ratio = mean_feature_count / self.X.shape[1]
            penalty = self.lambda_feature * selected_ratio
            mean_f2 = float(means["f2"])
            result = FitnessResult(
                chromosome_id=chromosome_id(chromosome),
                chromosome=chromosome,
                fitness=mean_f2 - penalty,
                mean_f2=mean_f2,
                mean_pr_auc=float(means["pr_auc"]),
                mean_recall=float(means["recall"]),
                mean_precision=float(means["precision"]),
                mean_f1=float(means["f1"]),
                mean_balanced_accuracy=float(means["balanced_accuracy"]),
                mean_roc_auc=float(means["roc_auc"]),
                mean_feature_count=mean_feature_count,
                mean_features_after_missing=float(means["n_features_after_missing_filter"]),
                mean_features_after_correlation=float(means["n_features_after_correlation_filter"]),
                mean_missing_indicators=float(means["n_missing_indicators"]),
                selected_feature_ratio=selected_ratio,
                feature_penalty=penalty,
                evaluation_seconds=time.perf_counter() - started,
                status="success",
                error_message="",
                convergence_warning_count=convergence_warning_count,
            )
        except Exception as exc:
            result = FitnessResult(
                chromosome_id=chromosome_id(chromosome),
                chromosome=chromosome,
                fitness=self.invalid_fitness,
                mean_f2=np.nan,
                mean_pr_auc=np.nan,
                mean_recall=np.nan,
                mean_precision=np.nan,
                mean_f1=np.nan,
                mean_balanced_accuracy=np.nan,
                mean_roc_auc=np.nan,
                mean_feature_count=np.nan,
                mean_features_after_missing=np.nan,
                mean_features_after_correlation=np.nan,
                mean_missing_indicators=np.nan,
                selected_feature_ratio=np.nan,
                feature_penalty=0.0,
                evaluation_seconds=time.perf_counter() - started,
                status="error",
                error_message=f"{type(exc).__name__}: {exc}",
                convergence_warning_count=convergence_warning_count,
            )
        self.cache[key] = result
        return result


def chromosome_id(chromosome: Chromosome) -> str:
    payload = json.dumps(chromosome.normalized_key(), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
