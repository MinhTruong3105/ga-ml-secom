from __future__ import annotations

from typing import Any

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from ..models.logistic import build_logistic_regression
from ..optimization.chromosome import Chromosome
from .feature_processor import FeatureProcessor
from .missing_filter import MissingRateFilter


def build_pipeline(
    chromosome: Chromosome,
    model_config: dict[str, Any],
    random_state: int,
    class_weight_override=None,
) -> Pipeline:
    scaler = _build_scaler(chromosome.scaler)
    class_weight = class_weight_override
    if class_weight is None:
        class_weight = {0: 1.0, 1: float(chromosome.class_weight_fail)}
    steps = [
        ("missing_filter", MissingRateFilter(chromosome.missing_threshold)),
        (
            "feature_processor",
            FeatureProcessor(
                use_missing_indicator=chromosome.use_missing_indicator,
                correlation_threshold=chromosome.correlation_threshold,
            ),
        ),
    ]
    if scaler is not None:
        steps.append(("scaler", scaler))
    steps.append(
        (
            "model",
            build_logistic_regression(
                C=chromosome.C,
                class_weight=class_weight,
                max_iter=model_config["max_iter"],
                solver=model_config["solver"],
                penalty=model_config["penalty"],
                random_state=random_state,
            ),
        )
    )
    return Pipeline(steps)


def build_baseline_pipeline(model_config: dict[str, Any], random_state: int) -> tuple[Pipeline, Chromosome]:
    baseline = Chromosome(
        missing_threshold=0.40,
        use_missing_indicator=True,
        scaler="robust",
        correlation_threshold=None,
        log10_C=0.0,
        class_weight_fail=1.0,
        decision_threshold=0.50,
    )
    pipeline = build_pipeline(
        baseline,
        model_config=model_config,
        random_state=random_state,
        class_weight_override="balanced",
    )
    return pipeline, baseline


def feature_counts_from_fitted_pipeline(pipeline: Pipeline) -> dict[str, int]:
    missing_filter = pipeline.named_steps["missing_filter"]
    processor = pipeline.named_steps["feature_processor"]
    return {
        "n_features_input": int(missing_filter.n_features_in_),
        "n_features_after_missing_filter": int(missing_filter.n_features_out_),
        "n_features_after_correlation_filter": int(processor.n_original_after_correlation_),
        "n_missing_indicators": int(processor.n_missing_indicators_),
        "n_features_to_model": int(processor.n_features_out_),
    }


def _build_scaler(name: str | None):
    if name is None or name == "none":
        return None
    if name == "standard":
        return StandardScaler()
    if name == "robust":
        return RobustScaler()
    raise ValueError(f"Unsupported scaler: {name}")
