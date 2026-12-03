from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .ga_ml.evaluation.experiment import build_report
from .ga_ml.tracking.experiment_logger import write_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild FIRST_GA_REPORT.md from saved CSV results")
    parser.add_argument("--results", default="results", help="Directory containing experiment outputs")
    args = parser.parse_args()
    output = Path(args.results).resolve()
    config = json.loads((output / "experiment_config.json").read_text(encoding="utf-8"))
    baseline = pd.read_csv(output / "baseline_outer_results.csv")
    ga = pd.read_csv(output / "ga_outer_results.csv")
    random_search = pd.read_csv(output / "random_search_outer_results.csv")
    combined = pd.concat([baseline, ga, random_search], ignore_index=True)
    comparison = pd.read_csv(output / "comparison_summary.csv")
    best = pd.read_csv(output / "best_chromosomes.csv")
    generations = pd.read_csv(output / "generation_history.csv")
    evaluations = pd.read_csv(output / "chromosome_evaluations.csv")
    cache = pd.read_csv(output / "cache_summary.csv")
    runtime = pd.read_csv(output / "runtime_summary.csv")
    if "actual_inner_pipeline_fit_attempts" not in cache.columns:
        cache["actual_inner_pipeline_fit_attempts"] = (
            cache["cache_misses_actual_pipeline_evaluations"] * int(config["cv"]["inner_folds"])
        )
        write_csv(cache, output / "cache_summary.csv")
    baseline_times = baseline.set_index(["run", "seed", "outer_fold"])[["fit_seconds", "predict_seconds"]]
    baseline_mask = runtime["method"].eq("baseline")
    for idx in runtime.index[baseline_mask]:
        key = (runtime.at[idx, "run"], runtime.at[idx, "seed"], runtime.at[idx, "outer_fold"])
        runtime.at[idx, "outer_fit_seconds"] = baseline_times.loc[key, "fit_seconds"]
        runtime.at[idx, "outer_predict_seconds"] = baseline_times.loc[key, "predict_seconds"]
    write_csv(runtime, output / "runtime_summary.csv")
    data_shape = (int(combined["outer_train_samples"].iloc[0] + combined["outer_test_samples"].iloc[0]), 474)
    report = build_report(
        config,
        data_shape,
        combined,
        comparison,
        best,
        generations,
        evaluations,
        cache,
        runtime,
    )
    (output / "FIRST_GA_REPORT.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
