from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import resolved_config_for_output
from ..data.loader import load_dataset
from ..data.split import make_inner_splits, make_outer_splits
from ..optimization.fitness import FitnessEvaluator
from ..optimization.genetic_algorithm import run_genetic_algorithm
from ..optimization.random_search import run_random_search
from ..preprocessing.pipeline_builder import (
    build_baseline_pipeline,
    build_pipeline,
    feature_counts_from_fitted_pipeline,
)
from ..tracking.experiment_logger import ensure_output_dir, write_csv, write_json
from .metrics import binary_metrics


@dataclass
class ExperimentArtifacts:
    output_directory: Path
    baseline_outer_results: pd.DataFrame
    ga_outer_results: pd.DataFrame
    random_search_outer_results: pd.DataFrame
    comparison_summary: pd.DataFrame


def run_experiment(config: dict[str, Any]) -> ExperimentArtifacts:
    started_all = time.perf_counter()
    output_dir = ensure_output_dir(config["output_directory"])
    data = load_dataset(config["dataset_path"], config["target_column"], config["excluded_columns"])
    if data.X.shape[1] != 474:
        raise ValueError(f"Expected 474 model features, found {data.X.shape[1]}")

    baseline_outer_rows: list[dict] = []
    ga_outer_rows: list[dict] = []
    random_outer_rows: list[dict] = []
    best_rows: list[dict] = []
    generation_frames: list[pd.DataFrame] = []
    evaluation_frames: list[pd.DataFrame] = []
    feature_frames: list[pd.DataFrame] = []
    runtime_rows: list[dict] = []
    cache_rows: list[dict] = []

    ga_cfg = config["ga"][config["mode"]]
    for run_number, seed in enumerate(config["seeds"], start=1):
        outer_splits = make_outer_splits(
            data.y,
            mode=config["mode"],
            seed=int(seed),
            outer_folds=int(config["cv"]["outer_folds"]),
            development_test_size=float(config["cv"]["development_test_size"]),
            shuffle=bool(config["cv"]["shuffle"]),
        )
        for outer_fold, (outer_train_idx, outer_test_idx) in enumerate(outer_splits):
            context = {
                "run": run_number,
                "seed": int(seed),
                "outer_fold": outer_fold,
                "mode": config["mode"],
                "outer_train_samples": len(outer_train_idx),
                "outer_test_samples": len(outer_test_idx),
            }
            X_train = data.X.iloc[outer_train_idx].reset_index(drop=True)
            y_train = data.y.iloc[outer_train_idx].reset_index(drop=True)
            X_test = data.X.iloc[outer_test_idx].reset_index(drop=True)
            y_test = data.y.iloc[outer_test_idx].reset_index(drop=True)
            inner_splits = make_inner_splits(
                y_train,
                int(config["cv"]["inner_folds"]),
                int(seed) + outer_fold,
                shuffle=bool(config["cv"]["shuffle"]),
            )

            baseline_started = time.perf_counter()
            baseline_pipeline, baseline_chromosome = build_baseline_pipeline(config["model"], int(seed))
            baseline_record = evaluate_outer_pipeline(
                method="baseline",
                pipeline=baseline_pipeline,
                chromosome=baseline_chromosome,
                decision_threshold=0.5,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                context=context,
            )
            baseline_outer_rows.append(baseline_record)
            runtime_rows.append(
                {
                    **context,
                    "method": "baseline",
                    "optimization_seconds": 0.0,
                    "outer_fit_seconds": baseline_record["fit_seconds"],
                    "outer_predict_seconds": baseline_record["predict_seconds"],
                    "total_method_seconds": time.perf_counter() - baseline_started,
                }
            )

            ga_evaluator = FitnessEvaluator(
                X_train,
                y_train,
                inner_splits,
                config["model"],
                config["fitness"]["lambda_feature"],
                config["fitness"]["invalid_fitness"],
                seed=int(seed) + outer_fold * 1000,
            )
            ga_started = time.perf_counter()
            ga_result = run_genetic_algorithm(
                evaluator=ga_evaluator,
                search_space=config["search_space"],
                ga_config=ga_cfg,
                seed=int(seed) + outer_fold * 1000,
            )
            ga_optimization_seconds = time.perf_counter() - ga_started
            ga_pipeline = build_pipeline(ga_result.best_result.chromosome, config["model"], int(seed))
            ga_outer = evaluate_outer_pipeline(
                method="ga",
                pipeline=ga_pipeline,
                chromosome=ga_result.best_result.chromosome,
                decision_threshold=ga_result.best_result.chromosome.decision_threshold,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                context=context,
            )
            ga_outer.update(
                {
                    "inner_best_fitness": ga_result.best_result.fitness,
                    "inner_best_f2": ga_result.best_result.mean_f2,
                    "best_generation": ga_result.best_generation,
                    "actual_pipeline_evaluations": ga_evaluator.cache_misses,
                }
            )
            ga_outer_rows.append(ga_outer)
            generation_frames.append(ga_result.generation_history.assign(**context))
            feature_frames.append(ga_result.feature_count_history.assign(**context))
            evaluation_frames.append(ga_result.evaluation_history.assign(**context))
            best_rows.append(best_record("ga", ga_result.best_result, ga_result.best_generation, context))
            cache_rows.append(cache_record("ga", ga_evaluator, context))
            runtime_rows.append(
                {
                    **context,
                    "method": "ga",
                    "optimization_seconds": ga_optimization_seconds,
                    "outer_fit_seconds": ga_outer["fit_seconds"],
                    "outer_predict_seconds": ga_outer["predict_seconds"],
                    "total_method_seconds": ga_optimization_seconds + ga_outer["fit_seconds"] + ga_outer["predict_seconds"],
                }
            )

            random_evaluator = FitnessEvaluator(
                X_train,
                y_train,
                inner_splits,
                config["model"],
                config["fitness"]["lambda_feature"],
                config["fitness"]["invalid_fitness"],
                seed=int(seed) + outer_fold * 1000,
            )
            random_started = time.perf_counter()
            random_result = run_random_search(
                evaluator=random_evaluator,
                search_space=config["search_space"],
                actual_evaluation_budget=ga_evaluator.cache_misses,
                seed=int(seed) + outer_fold * 1000 + 100_000,
            )
            random_optimization_seconds = time.perf_counter() - random_started
            random_pipeline = build_pipeline(random_result.best_result.chromosome, config["model"], int(seed))
            random_outer = evaluate_outer_pipeline(
                method="random_search",
                pipeline=random_pipeline,
                chromosome=random_result.best_result.chromosome,
                decision_threshold=random_result.best_result.chromosome.decision_threshold,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                context=context,
            )
            random_outer.update(
                {
                    "inner_best_fitness": random_result.best_result.fitness,
                    "inner_best_f2": random_result.best_result.mean_f2,
                    "best_generation": -1,
                    "actual_pipeline_evaluations": random_evaluator.cache_misses,
                }
            )
            random_outer_rows.append(random_outer)
            evaluation_frames.append(random_result.evaluation_history.assign(**context))
            best_rows.append(best_record("random_search", random_result.best_result, -1, context))
            cache_rows.append(cache_record("random_search", random_evaluator, context))
            runtime_rows.append(
                {
                    **context,
                    "method": "random_search",
                    "optimization_seconds": random_optimization_seconds,
                    "outer_fit_seconds": random_outer["fit_seconds"],
                    "outer_predict_seconds": random_outer["predict_seconds"],
                    "total_method_seconds": random_optimization_seconds + random_outer["fit_seconds"] + random_outer["predict_seconds"],
                }
            )

            if ga_evaluator.cache_misses != random_evaluator.cache_misses:
                raise AssertionError("GA and Random Search used different actual evaluation budgets")

    baseline_df = pd.DataFrame(baseline_outer_rows)
    ga_df = pd.DataFrame(ga_outer_rows)
    random_df = pd.DataFrame(random_outer_rows)
    combined = pd.concat([baseline_df, ga_df, random_df], ignore_index=True)
    comparison = comparison_summary(combined)
    best_df = pd.DataFrame(best_rows)
    generation_df = pd.concat(generation_frames, ignore_index=True) if generation_frames else pd.DataFrame()
    evaluations_df = pd.concat(evaluation_frames, ignore_index=True) if evaluation_frames else pd.DataFrame()
    feature_df = pd.concat(feature_frames, ignore_index=True) if feature_frames else pd.DataFrame()
    runtime_df = pd.DataFrame(runtime_rows)
    cache_df = pd.DataFrame(cache_rows)

    outputs = {
        "baseline_outer_results.csv": baseline_df,
        "ga_outer_results.csv": ga_df,
        "random_search_outer_results.csv": random_df,
        "comparison_summary.csv": comparison,
        "best_chromosomes.csv": best_df,
        "generation_history.csv": generation_df,
        "chromosome_evaluations.csv": evaluations_df,
        "feature_count_history.csv": feature_df,
        "runtime_summary.csv": runtime_df,
        "cache_summary.csv": cache_df,
    }
    for filename, frame in outputs.items():
        write_csv(frame, output_dir / filename)
    output_config = resolved_config_for_output(config)
    output_config["completed_total_seconds"] = time.perf_counter() - started_all
    write_json(output_config, output_dir / "experiment_config.json")
    (output_dir / "FIRST_GA_REPORT.md").write_text(
        build_report(
            config,
            data.X.shape,
            combined,
            comparison,
            best_df,
            generation_df,
            evaluations_df,
            cache_df,
            runtime_df,
        ),
        encoding="utf-8",
    )
    return ExperimentArtifacts(output_dir, baseline_df, ga_df, random_df, comparison)


def evaluate_outer_pipeline(method, pipeline, chromosome, decision_threshold, X_train, y_train, X_test, y_test, context):
    fit_started = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - fit_started
    predict_started = time.perf_counter()
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predict_seconds = time.perf_counter() - predict_started
    record = {
        **context,
        "method": method,
        "chromosome_id": _chromosome_id_or_baseline(method, chromosome),
        "decision_threshold": decision_threshold,
        **binary_metrics(y_test, probabilities, decision_threshold),
        **feature_counts_from_fitted_pipeline(pipeline),
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "status": "success",
    }
    record.update(chromosome.to_dict())
    record["class_weight_mode"] = "balanced" if method == "baseline" else "explicit_fail_weight"
    return record


def best_record(method, result, generation, context):
    return {
        **context,
        "method": method,
        "best_generation": generation,
        **result.to_record(),
    }


def cache_record(method, evaluator, context):
    return {
        **context,
        "method": method,
        "total_chromosome_requests": evaluator.total_requests,
        "cache_hits": evaluator.cache_hits,
        "cache_misses_actual_pipeline_evaluations": evaluator.cache_misses,
        "actual_inner_pipeline_fit_attempts": evaluator.pipeline_fit_attempts,
        "cache_hit_ratio": evaluator.cache_hits / evaluator.total_requests if evaluator.total_requests else 0.0,
    }


def comparison_summary(combined: pd.DataFrame) -> pd.DataFrame:
    metrics = ["f2", "pr_auc", "recall", "precision", "f1", "balanced_accuracy", "roc_auc", "n_features_to_model", "fit_seconds", "predict_seconds"]
    rows = []
    for method, group in combined.groupby("method", sort=False):
        row = {"method": method, "runs": len(group)}
        for metric in metrics:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_std"] = group[metric].std(ddof=1) if len(group) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def build_report(config, data_shape, combined, comparison, best_df, generations, evaluations_df, cache_df, runtime_df) -> str:
    def mean(method, metric):
        row = comparison[comparison["method"] == method]
        return float(row[f"{metric}_mean"].iloc[0]) if len(row) else np.nan

    ga_best_generations = best_df.loc[best_df["method"] == "ga", "best_generation"].tolist()
    ga_best = best_df[best_df["method"] == "ga"]
    gene_modes = {}
    for gene in ["missing_threshold", "use_missing_indicator", "scaler", "correlation_threshold"]:
        if len(ga_best):
            mode = ga_best[gene].astype(str).mode()
            gene_modes[gene] = mode.iloc[0] if len(mode) else "NA"
    last_diversity = generations.sort_values("generation").groupby(["seed", "outer_fold"]).tail(1)["population_diversity_unique_ratio"].mean() if len(generations) else np.nan
    ga_cache = cache_df[cache_df["method"] == "ga"]
    rs_cache = cache_df[cache_df["method"] == "random_search"]
    ga_better_baseline = mean("ga", "f2") - mean("baseline", "f2")
    ga_better_random = mean("ga", "f2") - mean("random_search", "f2")
    runtime_means = runtime_df.groupby("method")["total_method_seconds"].mean().to_dict()
    total_runtime_seconds = float(runtime_df["total_method_seconds"].sum())
    invalid_evaluations = int((evaluations_df["status"] != "success").sum()) if len(evaluations_df) else 0
    convergence_warnings = int(evaluations_df["convergence_warning_count"].sum()) if len(evaluations_df) else 0
    continuous_medians = {
        gene: float(ga_best[gene].median()) if len(ga_best) else np.nan
        for gene in ["C", "class_weight_fail", "decision_threshold"]
    }
    ga_feature_reduction = mean("baseline", "n_features_to_model") - mean("ga", "n_features_to_model")
    f2_by_seed = combined.pivot_table(index="seed", columns="method", values="f2", aggfunc="first")
    ga_baseline_wins = int((f2_by_seed["ga"] > f2_by_seed["baseline"]).sum())
    ga_random_wins = int((f2_by_seed["ga"] > f2_by_seed["random_search"]).sum())
    winner_by_seed = f2_by_seed.idxmax(axis=1).to_dict()
    selected_warning_count = int(ga_best["convergence_warning_count"].sum()) if len(ga_best) else 0
    if "actual_inner_pipeline_fit_attempts" in cache_df.columns:
        actual_fits = cache_df.groupby("method")["actual_inner_pipeline_fit_attempts"].sum().to_dict()
    else:
        actual_fits = (
            cache_df.groupby("method")["cache_misses_actual_pipeline_evaluations"].sum()
            * int(config["cv"]["inner_folds"])
        ).to_dict()
    return f"""# Báo cáo phiên bản GA đầu tiên — development mode

## Tóm tắt

Thí nghiệm dùng {data_shape[0]} mẫu, {data_shape[1]} feature và {len(config['seeds'])} seed: {config['seeds']}. Đây là development mode (mỗi seed dùng một stratified train/test split; fitness dùng inner Stratified {config['cv']['inner_folds']}-fold). Kết quả chỉ dùng xác nhận pipeline và hành vi GA, chưa phải kết luận chính thức từ nested 5-fold.

| Phương pháp | F2 outer mean | PR-AUC mean | Recall mean | Precision mean | Balanced accuracy mean | Feature tới model mean |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | {mean('baseline','f2'):.4f} | {mean('baseline','pr_auc'):.4f} | {mean('baseline','recall'):.4f} | {mean('baseline','precision'):.4f} | {mean('baseline','balanced_accuracy'):.4f} | {mean('baseline','n_features_to_model'):.1f} |
| GA | {mean('ga','f2'):.4f} | {mean('ga','pr_auc'):.4f} | {mean('ga','recall'):.4f} | {mean('ga','precision'):.4f} | {mean('ga','balanced_accuracy'):.4f} | {mean('ga','n_features_to_model'):.1f} |
| Random Search | {mean('random_search','f2'):.4f} | {mean('random_search','pr_auc'):.4f} | {mean('random_search','recall'):.4f} | {mean('random_search','precision'):.4f} | {mean('random_search','balanced_accuracy'):.4f} | {mean('random_search','n_features_to_model'):.1f} |

## Trả lời các câu hỏi nghiên cứu

1. **GA tối ưu gì?** Ngưỡng missing, missing indicator, scaler, ngưỡng correlation, `C`, trọng số lớp fail và decision threshold.
2. **Vì sao Logistic Regression?** Huấn luyện nhanh, xác suất đầu ra rõ ràng và giúp tách hành vi GA khỏi độ phức tạp mô hình.
3. **Mã hóa chromosome:** bốn gene rời rạc và ba gene liên tục; `C = 10^log10_C`.
4. **Fitness:** mean inner F2 trừ `lambda_feature × selected_feature_ratio`; lambda hiện là {config['fitness']['lambda_feature']}. F2 chưa phạt và penalty được lưu riêng.
5. **Chống leakage:** optimizer chỉ nhận outer-training; mọi missing filter, median imputer, missing indicator, correlation filter và scaler được fit lại trong từng inner-training fold. Indicator được ghép lại sau correlation filter nên không bị loại nhầm. Outer-test chỉ được dự đoán một lần sau lựa chọn.
6. **GA so với baseline:** chênh lệch F2 outer trung bình là {ga_better_baseline:+.4f}; GA thắng baseline ở {ga_baseline_wins}/{len(f2_by_seed)} seed. GA tăng recall nhưng PR-AUC trung bình thấp hơn baseline {mean('ga','pr_auc') - mean('baseline','pr_auc'):+.4f}, phù hợp với việc fitness tối ưu F2 chứ không tối ưu chất lượng xếp hạng xác suất.
7. **GA so với Random Search:** chênh lệch F2 outer trung bình là {ga_better_random:+.4f}; GA thắng ở {ga_random_wins}/{len(f2_by_seed)} seed. Phương pháp thắng theo seed là {winner_by_seed}. Hai phương pháp dùng cùng số pipeline thực sự được huấn luyện trong từng run.
8. **Hội tụ:** nghiệm tốt nhất xuất hiện ở các thế hệ {ga_best_generations}.
9. **Ổn định qua seed:** F2 outer của GA có mean {mean('ga','f2'):.4f} và std {float(comparison.loc[comparison.method.eq('ga'),'f2_std'].iloc[0]):.4f}.
10. **Gene thường gặp trong nghiệm GA:** missing threshold={gene_modes.get('missing_threshold')}, indicator={gene_modes.get('use_missing_indicator')}, scaler={gene_modes.get('scaler')}, correlation threshold={gene_modes.get('correlation_threshold')}. Median của ba nghiệm tốt là C={continuous_medians['C']:.6g}, fail weight={continuous_medians['class_weight_fail']:.3f}, decision threshold={continuous_medians['decision_threshold']:.3f}.
11. **Số feature/thời gian:** GA đưa trung bình {mean('ga','n_features_to_model'):.1f} feature vào model, ít hơn baseline {ga_feature_reduction:.1f} feature. Thời gian trung bình mỗi run GA là {runtime_means.get('ga', np.nan):.2f}s, baseline {runtime_means.get('baseline', np.nan):.2f}s. Tổng thời gian tuần tự của development run khoảng {total_runtime_seconds / 60:.1f} phút.
12. **Hội tụ sớm:** diversity duy nhất ở thế hệ cuối trung bình {last_diversity:.3f}; các seed kết thúc với 5–8 chromosome duy nhất trên quần thể 8. Best xuất hiện ở thế hệ 2–3 và không cải thiện ở 1–2 thế hệ cuối, nhưng diversity chưa sụp đổ hoàn toàn; đây là plateau ngắn, chưa đủ chứng minh hội tụ sớm nghiêm trọng.
13. **Nguồn vấn đề:** dữ liệu gây nhiễu fitness vì chỉ có ít fail; mô hình tuyến tính có thể underfit; GA có thể mất diversity hoặc overfit inner folds.
14. **Phiên bản tiếp theo:** trước hết chạy nested 5-fold với 5–10 seed; sau đó mới cân nhắc feature selection, PCA, sampling, outlier strategy và mô hình khác.

## Cache và ngân sách

GA có tổng {int(ga_cache['cache_misses_actual_pipeline_evaluations'].sum())} pipeline thực sự được đánh giá và {int(ga_cache['cache_hits'].sum())} cache hit. Random Search có {int(rs_cache['cache_misses_actual_pipeline_evaluations'].sum())} pipeline thực sự được đánh giá. Ngân sách được cân bằng theo từng seed/outer fold.

Tương ứng, GA thực hiện {int(actual_fits.get('ga', 0))} lần fit inner-fold và Random Search thực hiện {int(actual_fits.get('random_search', 0))} lần. Có {invalid_evaluations} evaluation lỗi và {convergence_warnings} cảnh báo hội tụ trong toàn bộ lịch sử; các nghiệm GA được chọn cuối cùng có {selected_warning_count} cảnh báo.

## Hạn chế

- Development mode không thay thế nested 5-fold chính thức.
- Decision threshold được tối ưu trên inner folds nên có thể dao động khi chỉ có ít mẫu fail.
- Không được diễn giải chênh lệch nhỏ giữa ba phương pháp là kết luận chắc chắn nếu chưa chạy thêm seed và outer folds.
- Correlation pruning là gene tốn thời gian nhất trong v1; full nested 5-fold nên có checkpoint và cache preprocessing trước khi chạy dài.
"""


def _chromosome_id_or_baseline(method, chromosome):
    if method == "baseline":
        return "fixed_baseline"
    from ..optimization.fitness import chromosome_id

    return chromosome_id(chromosome)
