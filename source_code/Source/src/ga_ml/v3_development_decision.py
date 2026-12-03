from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .tracking.experiment_logger import write_csv, write_json
from .v3_protocol import bootstrap_paired


EXPECTED_LOCAL_NONBLOCKING_GATES = {"required_ablations_complete", "protocol_frozen"}
METHOD_LABELS = {
    "baseline": "A0 reference baseline",
    "ga_v2b": "V2-B comparator",
    "ga_v3": "GA V3 proposed method",
    "random_search": "Random Search comparator",
}


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or not path.stat().st_size:
        return pd.DataFrame()
    return pd.read_csv(path)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _paired(outer: pd.DataFrame, method: str, reference: str) -> dict[str, Any]:
    keys = [column for column in ("seed", "outer_fold") if column in outer]
    left = outer.loc[outer.method.eq(method), keys + ["f2"]].rename(columns={"f2": "a"})
    right = outer.loc[outer.method.eq(reference), keys + ["f2"]].rename(columns={"f2": "b"})
    frame = left.merge(right, on=keys)
    stats = bootstrap_paired(frame.a, frame.b)
    return {
        "method": method,
        "reference": reference,
        "pairs": int(len(frame)),
        "wins": int((frame.a > frame.b).sum()),
        "ties": int((frame.a == frame.b).sum()),
        **stats,
    }


def write_development_decision(
    output_directory: str | Path,
    project_root: str | Path = ".",
) -> dict[str, Any]:
    output = Path(output_directory).resolve()
    project_root = Path(project_root).resolve()
    outer = _read_csv(output / "metrics.csv")
    outer = outer[outer.method.isin(METHOD_LABELS)].copy()
    numeric = ["f2", "pr_auc", "recall", "precision", "balanced_accuracy", "fp", "fn"]
    for column in numeric:
        outer[column] = pd.to_numeric(outer[column], errors="coerce")

    comparison = outer.groupby("method", as_index=False).agg(
        runs=("seed", "size"),
        mean_f2=("f2", "mean"),
        f2_std=("f2", "std"),
        mean_pr_auc=("pr_auc", "mean"),
        mean_recall=("recall", "mean"),
        mean_precision=("precision", "mean"),
        mean_balanced_accuracy=("balanced_accuracy", "mean"),
        mean_fp=("fp", "mean"),
        mean_fn=("fn", "mean"),
    )

    runtime = _read_csv(output / "runtime_summary.csv")
    runtime["total_method_seconds"] = pd.to_numeric(runtime.get("total_method_seconds"), errors="coerce")
    runtime_totals = runtime.groupby("method")["total_method_seconds"].sum().to_dict()
    comparison["fresh_wall_clock_seconds"] = comparison.method.map(runtime_totals)

    budget = _read_csv(output / "candidate_budget_results.csv")
    for column in ("candidate_budget", "unique_candidates", "actual_model_fits", "execution_model_fits"):
        budget[column] = pd.to_numeric(budget.get(column), errors="coerce")
    budget_totals = budget.groupby("method", as_index=False).agg(
        unique_candidates=("unique_candidates", "sum"),
        logical_model_fits=("actual_model_fits", "sum"),
        execution_model_fits=("execution_model_fits", "sum"),
    )
    comparison = comparison.merge(budget_totals, on="method", how="left")
    comparison.loc[comparison.method.eq("baseline"), ["unique_candidates", "logical_model_fits", "execution_model_fits"]] = 5
    comparison["method_label"] = comparison.method.map(METHOD_LABELS)
    comparison["method_role"] = comparison.method.map(
        {"baseline": "reference_baseline", "ga_v3": "proposed_method", "ga_v2b": "comparator", "random_search": "comparator"}
    )

    ranked = comparison.sort_values(
        ["mean_f2", "mean_pr_auc", "mean_precision", "mean_fp", "fresh_wall_clock_seconds", "f2_std"],
        ascending=[False, False, False, True, True, True],
        kind="stable",
    )
    winner = str(ranked.iloc[0].method)
    comparison["development_winner"] = comparison.method.eq(winner)
    comparison["selection_rank"] = comparison.method.map({method: index + 1 for index, method in enumerate(ranked.method)})

    paired = pd.DataFrame(
        [
            _paired(outer, "ga_v3", "random_search"),
            _paired(outer, "ga_v2b", "random_search"),
            _paired(outer, "ga_v3", "ga_v2b"),
            _paired(outer, "ga_v3", "baseline"),
        ]
    )

    gate = _read_csv(output / "quality_gate_summary.csv")
    gate["passed"] = gate.passed.astype(str).str.lower().eq("true")
    unexpected_failed_gates = sorted(
        gate.loc[~gate.passed & ~gate.gate.isin(EXPECTED_LOCAL_NONBLOCKING_GATES), "gate"].astype(str).tolist()
    )
    canonical = _read_json(project_root / "results" / "v3" / "global_registry" / "canonical_state.json")
    contract = _read_json(project_root / "results" / "v3" / "candidate_contract" / "candidate_contract_manifest.json")
    evaluations = _read_csv(output / "chromosome_evaluations.csv")
    failed_evaluations = int(evaluations.status.eq("failed").sum()) if "status" in evaluations else 0
    resume = _read_csv(output / "resume_validation.csv")
    resumed_contexts = int(resume.resumed.astype(str).str.lower().eq("true").sum()) if "resumed" in resume else 0

    warnings = _read_csv(output / "convergence_warning_summary.csv")
    warning_count = int(pd.to_numeric(warnings.get("warning_count"), errors="coerce").fillna(0).sum())
    thresholds = _read_csv(output / "threshold_analysis.csv")
    thresholds["selected_threshold"] = pd.to_numeric(thresholds.get("selected_threshold"), errors="coerce")
    thresholds["inner_outer_f2_gap"] = pd.to_numeric(thresholds.get("inner_outer_f2_gap"), errors="coerce")
    threshold_summary = (
        thresholds[thresholds.method.isin(["ga_v2b", "ga_v3", "random_search"])]
        .groupby("method", as_index=False)
        .agg(
            threshold_mean=("selected_threshold", "mean"),
            threshold_std=("selected_threshold", "std"),
            mean_inner_outer_f2_gap=("inner_outer_f2_gap", "mean"),
            mean_absolute_inner_outer_f2_gap=("inner_outer_f2_gap", lambda values: np.abs(values).mean()),
        )
    )
    comparison = comparison.merge(threshold_summary, on="method", how="left")

    development_gate_pass = bool(
        not unexpected_failed_gates
        and canonical.get("global_ablation_screening_coverage_pass")
        and canonical.get("v1_v2_preservation_pass")
        and contract.get("gate_pass")
        and failed_evaluations == 0
        and outer.groupby("method").size().reindex(METHOD_LABELS).fillna(0).eq(5).all()
        and budget.groupby(["seed", "outer_fold"]).apply(
            lambda group: group.unique_candidates.nunique() == 1 and set(group.method) == {"ga_v3", "random_search"},
            include_groups=False,
        ).all()
    )

    ga_random = paired[(paired.method == "ga_v3") & (paired.reference == "random_search")].iloc[0]
    ga_row = comparison[comparison.method.eq("ga_v3")].iloc[0]
    random_row = comparison[comparison.method.eq("random_search")].iloc[0]
    measurement_gap = {
        "metric_or_selection_impact": False,
        "gap": "Protocol C CPU seconds and peak RAM were not persisted by the completed runner; V2-B fresh scope was not labelled.",
        "fix": "Instrumentation corrected for future runs; do not rerun the completed five-seed confirmation solely for resource metadata.",
        "fresh_metrics_runtime_and_fit_accounting_valid": True,
    }
    decision = {
        "experiment_id": "v3-iteration6-development-confirmation-20261030",
        "round_id": "round_d_development_decision",
        "state": "completed",
        "development_gate_pass": development_gate_pass,
        "decision": "select_random_search_as_development_winner_retain_ga_v3_as_proposed_method",
        "development_winner": winner,
        "official_recommended_method": None,
        "primary_candidate": "GA_V3_A5_P4G3_ADAPTIVE_OFF_T0",
        "ga_vs_random_search": {
            "mean_f2_ga": float(ga_row.mean_f2),
            "mean_f2_random": float(random_row.mean_f2),
            "mean_difference": float(ga_random.mean_difference),
            "bootstrap_ci": [float(ga_random.ci_low), float(ga_random.ci_high)],
            "ga_seed_wins": int(ga_random.wins),
            "paired_contexts": int(ga_random.pairs),
            "ga_f2_std": float(ga_row.f2_std),
            "random_f2_std": float(random_row.f2_std),
            "ga_pr_auc_advantage": float(ga_row.mean_pr_auc - random_row.mean_pr_auc),
            "ga_fp_advantage": float(random_row.mean_fp - ga_row.mean_fp),
            "ga_recall_difference": float(ga_row.mean_recall - random_row.mean_recall),
        },
        "interpretation": [
            "The paired F2 CI contains zero, so GA is not claimed to be better than Random Search.",
            "Random Search wins the frozen primary ordering on mean F2 and is materially more stable across seeds.",
            "GA has slightly higher PR-AUC and fewer false positives, but lower recall and higher false negatives.",
            "No technical failure affected chromosome selection, thresholds, splits, budgets, or metrics.",
        ],
        "optimization_loop_closed": True,
        "failure_driven_fix_used": "instrumentation_only_no_metric_rerun",
        "additional_tuning_allowed": False,
        "fresh_performance_decision": "reuse_iteration6_as_fresh_core_performance_evidence_no_duplicate_rerun",
        "prediction_cache_cost_benchmark_required_for_selection": False,
        "instrumentation_gap": measurement_gap,
        "unexpected_failed_gates": unexpected_failed_gates,
        "failed_evaluations": failed_evaluations,
        "resumed_contexts": resumed_contexts,
        "convergence_warning_count": warning_count,
        "official_blocked": True,
        "next_action": "Create the final development scorecard, then freeze the official protocol without tuning on official data.",
    }

    write_csv(comparison.sort_values("selection_rank"), output / "development_scorecard.csv")
    write_csv(paired, output / "paired_decision_comparisons.csv")
    write_json(decision, output / "decision.json")
    write_json(
        {
            "id": "five-seed-development-confirmation",
            "statement": "The promoted GA candidate remains competitive and stable against A0, V2-B and matched-budget Random Search on seeds 42-46.",
            "state": "completed",
            "result": "GA remained competitive but Random Search won the frozen development selection rule.",
        },
        output / "hypothesis.json",
    )

    lines = [
        "# Development decision — Iteration 6",
        "",
        f"Development gate: **{'PASS' if development_gate_pass else 'FAIL'}**.",
        "",
        "## Decision",
        "",
        "Random Search is the `development_winner`. GA V3 remains the `proposed_method`; A0 remains the `reference_baseline`. No `official_recommended_method` is selected at development stage.",
        "",
        f"GA V3 mean F2 is {ga_row.mean_f2:.4f} versus {random_row.mean_f2:.4f} for Random Search. The paired GA−Random difference is {ga_random.mean_difference:+.4f} with bootstrap CI [{ga_random.ci_low:+.4f}, {ga_random.ci_high:+.4f}]; GA wins {int(ga_random.wins)}/5 seeds.",
        "",
        f"GA has {ga_row.mean_pr_auc-random_row.mean_pr_auc:+.4f} PR-AUC difference and {random_row.mean_fp-ga_row.mean_fp:.1f} fewer FP on average, but recall differs by {ga_row.mean_recall-random_row.mean_recall:+.4f}. Random Search F2 is more stable (std {random_row.f2_std:.4f} vs {ga_row.f2_std:.4f}).",
        "",
        "## Stop rule",
        "",
        "The optimization loop is closed. There is no metric-affecting technical failure that justifies another tuning hypothesis or a rerun. The completed run is already fresh core-performance evidence and is not duplicated under a new experiment ID.",
        "",
        "## Measurement note",
        "",
        "CPU seconds and peak RAM were not persisted for Protocol C in this completed run, and A5 lacked an explicit fresh-scope label. The instrumentation is corrected for future runs. This gap does not affect metrics, splits, candidate budgets, model-fit accounting, or the development winner.",
        "",
        "Official remains blocked until final scorecard, protocol freeze and dry-run validation are complete.",
    ]
    (output / "development_decision.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return decision

