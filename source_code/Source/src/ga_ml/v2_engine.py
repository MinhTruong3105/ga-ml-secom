from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
import warnings
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, StandardScaler

from .evaluation.metrics import binary_metrics
from .models.logistic import build_logistic_regression
from .optimization.chromosome import Chromosome, chromosome_distance, crossover, mutate, random_chromosome
from .optimization.fitness import chromosome_id
from .preprocessing.correlation_filter import CorrelationFilter
from .preprocessing.missing_filter import MissingRateFilter


def stable_hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, default=str, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def split_hash(splits: list[tuple[np.ndarray, np.ndarray]]) -> str:
    return stable_hash([(a.tolist(), b.tolist()) for a, b in splits])


def preprocessing_key(chromosome: Chromosome) -> tuple:
    return (
        None if chromosome.missing_threshold is None else round(float(chromosome.missing_threshold), 8),
        bool(chromosome.use_missing_indicator), chromosome.scaler or "none",
        None if chromosome.correlation_threshold is None else round(float(chromosome.correlation_threshold), 8),
    )


def model_fit_key(chromosome: Chromosome, fold_identity: str, seed: int, pipeline_version: str = "v2", cache_schema_version: int = 2,
                  model_signature: str = "", class_weight_mode: str = "explicit") -> tuple:
    """Threshold is intentionally excluded: it never changes fitted probabilities."""
    return (
        fold_identity, preprocessing_key(chromosome), round(float(chromosome.log10_C), 8),
        round(float(chromosome.class_weight_fail), 8), str(class_weight_mode), str(model_signature),
        int(seed), str(pipeline_version), int(cache_schema_version),
    )


def threshold_curve(y_true, probabilities, grid: np.ndarray) -> list[dict[str, float]]:
    """Return every deterministic inner-OOF threshold candidate and its metrics."""
    rows = []
    for threshold in grid:
        metrics = binary_metrics(y_true, probabilities, float(threshold))
        rows.append({"threshold": float(threshold), **metrics})
    return rows


def choose_threshold(y_true, probabilities, grid: np.ndarray) -> tuple[float, dict[str, float]]:
    candidates = []
    for row in threshold_curve(y_true, probabilities, grid):
        threshold = row["threshold"]
        metrics = {key: value for key, value in row.items() if key != "threshold"}
        candidates.append((metrics["f2"], metrics["recall"], metrics["precision"], -abs(threshold - 0.5), -threshold, threshold, metrics))
    winner = max(candidates, key=lambda x: x[:5])
    return winner[5], winner[6]


@dataclass(frozen=True)
class V2FitnessResult:
    chromosome_id: str
    chromosome: Chromosome
    fitness: float
    metrics: dict[str, float]
    decision_threshold: float
    feature_count: float
    evaluation_seconds: float
    status: str
    error_message: str = ""
    convergence_warning_count: int = 0
    cache_hit: bool = False

    def to_record(self) -> dict[str, Any]:
        row = {"chromosome_id": self.chromosome_id, "fitness": self.fitness, **self.metrics,
               "decision_threshold": self.decision_threshold, "mean_feature_count": self.feature_count,
               "evaluation_seconds": self.evaluation_seconds, "status": self.status,
               "error_message": self.error_message, "convergence_warning_count": self.convergence_warning_count,
               "cache_hit": self.cache_hit, **self.chromosome.to_dict()}
        row["decision_threshold"] = self.decision_threshold
        return row


class V2FitnessEvaluator:
    def __init__(self, X: pd.DataFrame, y: pd.Series, inner_splits, model_config, fitness_config,
                 seed: int, context: dict[str, Any], cache_config: dict[str, Any] | None = None,
                 threshold_mode: str = "gene", threshold_config: dict[str, Any] | None = None):
        self.X, self.y = X.reset_index(drop=True), y.reset_index(drop=True)
        self.inner_splits = [(np.asarray(a), np.asarray(b)) for a, b in inner_splits]
        self.model_config, self.fitness_config, self.seed = model_config, fitness_config, int(seed)
        self.context, self.threshold_mode = dict(context), threshold_mode
        self.cache_config = cache_config or {"enabled": True, "chromosome_cache": True, "preprocessing_cache": True, "prediction_cache": True}
        tc = threshold_config or {"grid_start": .1, "grid_stop": .9, "grid_step": .01}
        self.threshold_grid = np.round(np.arange(tc["grid_start"], tc["grid_stop"] + tc["grid_step"] / 2, tc["grid_step"]), 10)
        self.threshold_curve_persistence = str(tc.get("curve_persistence", "all"))
        if self.threshold_curve_persistence not in {"all", "winner", "none"}:
            raise ValueError("threshold.curve_persistence must be all, winner, or none")
        self.fitness_cache: dict[tuple, V2FitnessResult] = {}
        self.preprocess_cache: dict[tuple, tuple[np.ndarray, np.ndarray, int]] = {}
        self.prediction_cache: dict[tuple, tuple[np.ndarray, np.ndarray, int, int]] = {}
        self.profile_events: list[dict[str, Any]] = []
        self.cache_events: list[dict[str, Any]] = []
        self.convergence_rows: list[dict[str, Any]] = []
        self.threshold_curve_rows: list[dict[str, Any]] = []
        self.total_requests = self.fitness_hits = self.preprocessing_hits = self.prediction_hits = 0
        self.unique_chromosomes: set[tuple] = set()
        self.unique_preprocessing: set[tuple] = set()
        self.unique_models: set[tuple] = set()
        self.actual_model_fits = self.fit_attempts = 0
        self.split_hash = split_hash(self.inner_splits)
        self.model_signature = stable_hash(self.model_config)
        self.fitness_signature = stable_hash({"fitness": self.fitness_config, "threshold_grid": self.threshold_grid.tolist()})
        self._persisted_threshold_curve_ids: set[str] = set()

    def _record_threshold_curve(self, chromosome, curve, fold_curves, threshold):
        cid = chromosome_id(chromosome)
        if cid in self._persisted_threshold_curve_ids:
            return
        curve_summaries=[]
        for index in range(len(curve)):
            summary={}
            for metric in ["f2","pr_auc","recall","precision","fp","fn","tp","tn"]:
                values=np.asarray([fold_curve[index][metric] for fold_curve in fold_curves],dtype=float)
                summary[f"fold_{metric}_mean"]=float(np.nanmean(values))
                summary[f"fold_{metric}_std"]=float(np.nanstd(values,ddof=1)) if len(values)>1 else 0.0
                summary[f"fold_{metric}_se"]=float(summary[f"fold_{metric}_std"]/np.sqrt(len(values))) if len(values) else np.nan
            curve_summaries.append(summary)
        self.threshold_curve_rows.extend(
            {
                **self.context, "chromosome_id":cid, **row,
                "selected":bool(row["threshold"]==threshold), "source":"inner_oof",
                "curve_scope":"inner_oof_pooled", "inner_fold":-1,
                **curve_summaries[index],
            }
            for index,row in enumerate(curve)
        )
        self.threshold_curve_rows.extend(
            {
                **self.context, "chromosome_id":cid, **row,
                "selected":bool(row["threshold"]==threshold), "source":"inner_fold",
                "curve_scope":"inner_fold", "inner_fold":fold_index,
            }
            for fold_index,fold_curve in enumerate(fold_curves)
            for row in fold_curve
        )
        self._persisted_threshold_curve_ids.add(cid)

    def persist_selected_threshold_curve(self, chromosome: Chromosome) -> float | None:
        """Persist a complete curve for one selected chromosome only.

        Prediction-cache hits make this a zero-fit replay in the normal V3
        configuration.  If a required prediction was evicted, only this winner
        is refit rather than retaining curves for every searched candidate.
        """
        if self.threshold_mode != "inner" or self.threshold_curve_persistence == "none":
            return None
        cid=chromosome_id(chromosome)
        if cid in self._persisted_threshold_curve_ids:
            return None
        folds=[]
        for fold,(tr,va) in enumerate(self.inner_splits):
            probs,truth,features,_=self._predictions(chromosome,fold,tr,va)
            folds.append((truth,probs,features))
        all_y=np.concatenate([x[0] for x in folds]); all_p=np.concatenate([x[1] for x in folds])
        curve=threshold_curve(all_y,all_p,self.threshold_grid)
        fold_curves=[threshold_curve(y,p,self.threshold_grid) for y,p,_ in folds]
        ranked=max(curve,key=lambda row:(row["f2"],row["recall"],row["precision"],-abs(row["threshold"]-.5),-row["threshold"]))
        threshold=float(ranked["threshold"])
        self._record_threshold_curve(chromosome,curve,fold_curves,threshold)
        return threshold

    @property
    def cache_hits(self):
        return self.fitness_hits

    @property
    def cache_misses(self):
        return len(self.unique_chromosomes)

    def _event(self, chromosome, fold, stage, duration, hit=False, status="success"):
        self.profile_events.append({**self.context, "pipeline_version": self.context.get("pipeline_version", "v2"), "inner_fold": fold,
            "chromosome_id": chromosome_id(chromosome), "stage": stage,
            "duration_seconds": duration, "cache_hit": hit, "status": status})

    def _cache_event(self, chromosome, fold, layer, key, hit, saved=0):
        self.cache_events.append({**self.context, "inner_fold": fold, "chromosome_id": chromosome_id(chromosome),
            "cache_layer": layer, "cache_key_hash": stable_hash(key)[:16], "cache_hit": hit,
            "estimated_fits_avoided": saved})

    def _preprocess(self, chromosome, fold, train_idx, valid_idx):
        pkey = (self.context.get("dataset_fold_identity"), self.context.get("pipeline_version", "v2"), int(self.context.get("cache_schema_version", 2)), fold, preprocessing_key(chromosome),
                stable_hash(train_idx.tolist())[:12], stable_hash(valid_idx.tolist())[:12])
        self.unique_preprocessing.add(pkey)
        if self.cache_config.get("enabled", True) and self.cache_config.get("preprocessing_cache", True) and pkey in self.preprocess_cache:
            self.preprocessing_hits += 1
            self._cache_event(chromosome, fold, "preprocessing", pkey, True)
            return self.preprocess_cache[pkey]
        self._cache_event(chromosome, fold, "preprocessing", pkey, False)
        Xtr, Xva = self.X.iloc[train_idx], self.X.iloc[valid_idx]
        t = time.perf_counter(); missing = MissingRateFilter(chromosome.missing_threshold).fit(Xtr)
        Xtr = missing.transform(Xtr); Xva = missing.transform(Xva); self._event(chromosome, fold, "missing_rate_filter", time.perf_counter()-t)
        indicators_tr = Xtr.isna().to_numpy(dtype=float)[:, np.flatnonzero(Xtr.isna().any(axis=0).to_numpy())] if chromosome.use_missing_indicator else np.empty((len(Xtr), 0))
        indicator_cols = np.flatnonzero(Xtr.isna().any(axis=0).to_numpy()) if chromosome.use_missing_indicator else np.array([], dtype=int)
        indicators_va = Xva.isna().to_numpy(dtype=float)[:, indicator_cols] if len(indicator_cols) else np.empty((len(Xva), 0))
        t = time.perf_counter(); imputer = SimpleImputer(strategy="median", keep_empty_features=True); tr = imputer.fit_transform(Xtr); va = imputer.transform(Xva); self._event(chromosome, fold, "median_imputation", time.perf_counter()-t)
        t = time.perf_counter(); corr = CorrelationFilter(chromosome.correlation_threshold).fit(tr); tr = corr.transform(tr); va = corr.transform(va); self._event(chromosome, fold, "correlation_filter", time.perf_counter()-t)
        t = time.perf_counter(); tr = np.hstack([tr, indicators_tr]); va = np.hstack([va, indicators_va]); self._event(chromosome, fold, "missing_indicator", time.perf_counter()-t)
        t = time.perf_counter()
        scaler = StandardScaler() if chromosome.scaler == "standard" else RobustScaler() if chromosome.scaler == "robust" else None
        if scaler is not None: tr = scaler.fit_transform(tr); va = scaler.transform(va)
        self._event(chromosome, fold, "scaling", time.perf_counter()-t)
        value = (np.asarray(tr), np.asarray(va), int(tr.shape[1]))
        if self.cache_config.get("preprocessing_cache", True): self.preprocess_cache[pkey] = value
        return value

    def _predictions(self, chromosome, fold, train_idx, valid_idx):
        fid = f"{self.context.get('dataset_fold_identity')}:{fold}:{stable_hash(train_idx.tolist())[:12]}:{self.context.get('class_weight_mode','explicit')}"
        mkey = model_fit_key(
            chromosome, fid, self.seed + fold, self.context.get("pipeline_version", "v2"),
            int(self.context.get("cache_schema_version", 2)), self.model_signature,
            self.context.get("class_weight_mode", "explicit"),
        )
        self.unique_models.add(mkey)
        if self.cache_config.get("enabled", True) and self.cache_config.get("prediction_cache", True) and mkey in self.prediction_cache:
            self.prediction_hits += 1; self._cache_event(chromosome, fold, "prediction", mkey, True, 1)
            return self.prediction_cache[mkey]
        self._cache_event(chromosome, fold, "prediction", mkey, False)
        tr, va, features = self._preprocess(chromosome, fold, train_idx, valid_idx)
        class_weight = "balanced" if self.context.get("class_weight_mode") == "balanced" else {0: 1.0, 1: float(chromosome.class_weight_fail)}
        model = build_logistic_regression(chromosome.C, class_weight, self.model_config["max_iter"], self.model_config["solver"], self.model_config["penalty"], self.seed + fold)
        if "tol" in self.model_config: model.set_params(tol=float(self.model_config["tol"]))
        t = time.perf_counter(); self.fit_attempts += 1
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning); model.fit(tr, self.y.iloc[train_idx])
        fit_time = time.perf_counter()-t; warning_count = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        self.actual_model_fits += 1; self._event(chromosome, fold, "logistic_regression_fit", fit_time, status="success_with_warning" if warning_count else "success_converged")
        t = time.perf_counter(); probs = model.predict_proba(va)[:, 1]; self._event(chromosome, fold, "probability_prediction", time.perf_counter()-t)
        n_iter = int(np.max(model.n_iter_)); self.convergence_rows.append({**self.context, "inner_fold": fold, "chromosome_id": chromosome_id(chromosome), "solver": model.solver, "penalty": "l2", "C": chromosome.C, "class_weight_fail": chromosome.class_weight_fail, "class_weight_mode": self.context.get("class_weight_mode", "explicit"), "scaler": chromosome.scaler, "n_iter": n_iter, "warning_count": warning_count, "status": "success_with_warning" if warning_count else "success_converged"})
        value = (np.asarray(probs), self.y.iloc[valid_idx].to_numpy(), features, warning_count)
        if self.cache_config.get("prediction_cache", True): self.prediction_cache[mkey] = value
        return value

    def evaluate(self, chromosome: Chromosome) -> V2FitnessResult:
        self.total_requests += 1
        ckey = (
            self.context.get("dataset_fold_identity"), self.split_hash,
            self.context.get("pipeline_version", "v2"), int(self.context.get("cache_schema_version", 2)),
            self.model_signature, self.fitness_signature,
            self.context.get("class_weight_mode", "explicit"), self.seed, self.threshold_mode,
            chromosome.normalized_key(),
        )
        if self.threshold_mode == "inner": ckey = ckey[:-1] + (chromosome.normalized_key()[:-1],)
        self.unique_chromosomes.add(ckey); started = time.perf_counter()
        if self.cache_config.get("chromosome_cache", True) and ckey in self.fitness_cache:
            self.fitness_hits += 1; self._cache_event(chromosome, -1, "fitness", ckey, True)
            return replace(self.fitness_cache[ckey], cache_hit=True, evaluation_seconds=0.0)
        self._cache_event(chromosome, -1, "fitness", ckey, False)
        try:
            folds, warnings_total = [], 0
            for fold, (tr, va) in enumerate(self.inner_splits):
                probs, truth, features, wc = self._predictions(chromosome, fold, tr, va)
                folds.append((truth, probs, features)); warnings_total += wc
            t = time.perf_counter()
            all_y = np.concatenate([x[0] for x in folds]); all_p = np.concatenate([x[1] for x in folds])
            threshold = chromosome.decision_threshold
            if self.threshold_mode == "inner":
                curve = threshold_curve(all_y, all_p, self.threshold_grid)
                fold_curves = [threshold_curve(y, p, self.threshold_grid) for y, p, _ in folds]
                ranked = max(
                    curve,
                    key=lambda row: (
                        row["f2"], row["recall"], row["precision"],
                        -abs(row["threshold"] - 0.5), -row["threshold"],
                    ),
                )
                threshold = float(ranked["threshold"])
                if self.threshold_curve_persistence == "all":
                    self._record_threshold_curve(chromosome,curve,fold_curves,threshold)
            fold_metrics = [binary_metrics(y, p, threshold) for y, p, _ in folds]
            metrics = {f"mean_{k}": float(np.nanmean([m[k] for m in fold_metrics])) for k in ["f2","pr_auc","recall","precision","f1","balanced_accuracy","roc_auc"]}
            feature_count = float(np.mean([x[2] for x in folds])); penalty = float(self.fitness_config.get("lambda_feature", 0)) * feature_count / self.X.shape[1]
            self._event(chromosome, -1, "thresholding_and_metrics", time.perf_counter()-t)
            result = V2FitnessResult(chromosome_id(chromosome), chromosome, metrics["mean_f2"]-penalty, metrics, float(threshold), feature_count, time.perf_counter()-started, "success_with_warning" if warnings_total else "success_converged", convergence_warning_count=warnings_total)
        except Exception as exc:
            result = V2FitnessResult(chromosome_id(chromosome), chromosome, float(self.fitness_config.get("invalid_fitness", -1)), {}, chromosome.decision_threshold, np.nan, time.perf_counter()-started, "failed", f"{type(exc).__name__}: {exc}")
        self.fitness_cache[ckey] = result
        self._event(chromosome, -1, "chromosome_total", time.perf_counter()-started, status=result.status)
        return result

    def cache_summary(self) -> dict[str, Any]:
        return {**self.context, "chromosome_requests": self.total_requests, "unique_normalized_chromosomes": len(self.unique_chromosomes), "unique_preprocessing_configurations": len(self.unique_preprocessing), "unique_model_fit_configurations": len(self.unique_models), "actual_model_fits": self.actual_model_fits, "inner_fold_fits": self.fit_attempts, "fitness_cache_hits": self.fitness_hits, "preprocessing_cache_hits": self.preprocessing_hits, "prediction_cache_hits": self.prediction_hits, "estimated_fits_avoided": self.prediction_hits}



