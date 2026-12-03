from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .tracking.experiment_logger import write_csv, write_json
from .v3_experiment import REQUIRED_ABLATIONS
from .v3_protocol import deterministic_baseline_scorecard, evaluate_quality_gates


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or not path.stat().st_size:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _required_ablation_coverage(output: Path, expected_contexts: int) -> tuple[dict[str, int], bool]:
    frames = []
    for name in ("ablation_results.csv", "ga_component_ablation_results.csv"):
        frame = _read_csv(output / name)
        if {"ablation", "seed", "outer_fold", "status"}.issubset(frame.columns):
            frames.append(frame[["ablation", "seed", "outer_fold", "status"]])
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["ablation", "seed", "outer_fold", "status"])
    coverage = {
        name: int(len(combined[(combined.ablation.eq(name)) & (combined.status.eq("completed"))].drop_duplicates(["seed", "outer_fold"])))
        for name in sorted(REQUIRED_ABLATIONS)
    }
    return coverage, all(value == expected_contexts for value in coverage.values())


def audit_development(output: str | Path, project_root: str | Path = ".") -> dict[str, Any]:
    output = Path(output)
    project_root = Path(project_root).resolve()
    config = json.loads((output / "experiment_config.json").read_text(encoding="utf-8-sig"))
    experiment_id = config["experiment_id"]
    seeds = sorted(set(int(x) for x in config.get("seeds", [])))
    expected_contexts = len(seeds)
    coverage, ablations_complete = _required_ablation_coverage(output, expected_contexts)

    outer_frames = []
    for filename in ("baseline_outer_results.csv", "ga_v3_results.csv", "random_search_results.csv"):
        frame = _read_csv(output / filename)
        if len(frame):
            outer_frames.append(frame)
    outer = pd.concat(outer_frames, ignore_index=True) if outer_frames else pd.DataFrame()
    cache = _read_csv(output / "cache_summary.csv")
    runtime = _read_csv(output / "runtime_summary.csv")
    warnings = _read_csv(output / "convergence_warning_summary.csv")
    budget = _read_csv(output / "candidate_budget_results.csv")
    resume = _read_csv(output / "resume_validation.csv")
    splits = _read_csv(output / "split_metadata.csv")
    preservation = _read_csv(output / "preservation_validation.csv")
    curves = _read_csv(output / "threshold_curve.csv")
    evaluations = _read_csv(output / "chromosome_evaluations.csv")

    core_counts = outer[outer.method.isin(["baseline", "ga_v3", "random_search"])].groupby("method").size() if len(outer) else pd.Series(dtype=int)
    core_complete = all(int(core_counts.get(method, 0)) == expected_contexts for method in ("baseline", "ga_v3", "random_search"))
    budget_groups = budget.groupby(["seed", "outer_fold"]) if {"seed", "outer_fold", "method", "candidate_budget"}.issubset(budget.columns) else []
    fair_budget = bool(len(budget)) and all(group.method.nunique() == 2 and group.unique_candidates.nunique() == 1 for _, group in budget_groups)
    search_runtime = runtime[runtime.method.isin(["ga_v3", "random_search"])] if len(runtime) and "method" in runtime else pd.DataFrame()
    fresh_measurement = bool(
        len(search_runtime)
        and "runtime_measurement_scope" in search_runtime
        and search_runtime.runtime_measurement_scope.eq("fresh_run").all()
        and pd.to_numeric(search_runtime.actual_model_fits, errors="coerce").gt(0).all()
    )
    curve_contexts = curves[["method", "seed", "outer_fold"]].drop_duplicates() if {"method", "seed", "outer_fold"}.issubset(curves.columns) else pd.DataFrame()
    full_curves = bool(len(curve_contexts)) and all(len(curve_contexts[curve_contexts.method.eq(method)]) == expected_contexts for method in ("ga_v3", "random_search"))
    tests_text = (project_root / "results" / "v3" / "test_summary.txt").read_text(encoding="utf-8", errors="ignore") if (project_root / "results" / "v3" / "test_summary.txt").exists() else ""
    random_resume = bool(len(resume) and "ablation" in resume and resume.ablation.eq("protocol_c_random_search").any() and resume.loc[resume.ablation.eq("protocol_c_random_search"), "status"].eq("completed").all())

    gates, passed = evaluate_quality_gates({
        "unit_tests": ("tests passed" in tests_text, "Latest recorded regression suite passed"),
        "required_ablations_complete": (ablations_complete, f"Required coverage A0-A5/G0-G5; observed={coverage}"),
        "resume_validation": (bool(len(resume) and resume.equivalence_unit_test.eq("passed").all()), "Checkpoint/resume validation passed"),
        "random_search_checkpointing": (random_resume, "Random Search checkpoint completed for every development context"),
        "no_failed_evaluations": (not bool(len(evaluations) and evaluations.status.eq("failed").any()), "No chromosome evaluation failed"),
        "core_methods_complete": (core_complete, "Reference baseline, GA V3 and Random Search completed all development seeds"),
        "equal_candidate_budget": (fair_budget, "GA and Random Search used equal unique-candidate budgets"),
        "split_reuse": (bool(len(splits) and splits.shared_by_all_methods.astype(bool).all()), "Compared methods reused identical inner splits"),
        "development_five_seeds": (len(seeds) >= 5, "Five development seeds are present"),
        "fresh_measurement_accounting": (fresh_measurement, "Runtime and execution fits must come only from fresh empty-cache runs"),
        "full_threshold_curve_persistence": (full_curves, "Every GA/Random development context must persist the complete inner-OOF grid"),
        "protocol_frozen": (bool(config.get("protocol_frozen", False)), "Protocol is explicitly frozen"),
        "v1_v2_preserved": (bool(len(preservation) and preservation.preserved.astype(bool).all()), "V1/V2 SHA-256 preservation verified"),
    })

    score = deterministic_baseline_scorecard(outer, cache, runtime, warnings, passed, budget=budget)
    write_csv(score, output / "baseline_selection_scorecard.csv")
    write_csv(gates, output / "quality_gate_summary.csv")
    final_label = "development_baseline_candidate"
    gate_payload = {"experiment_id": experiment_id, "scope": "development_measurement_audit", "quality_gate_pass": bool(passed), "official_eligible": bool(passed), "final_label": final_label, "gates": gates.to_dict(orient="records")}
    write_json(gate_payload, output / "quality_gate_summary.json")
    write_csv(gates, project_root / "results" / "v3" / "quality_gate_summary.csv")
    write_json(gate_payload, project_root / "results" / "v3" / "quality_gate_summary.json")
    manifest = {
        "pipeline_version": "v3", "experiment_id": experiment_id,
        "round_id": "round0_measurement_audit", "mode": "development",
        "config_sha256": _sha256(output / "experiment_config.json"),
        "quality_gate_pass": bool(passed), "official_eligible": bool(passed),
        "final_label": final_label, "required_ablation_coverage": coverage,
        "measurement_status": "invalid_for_runtime_comparison" if not fresh_measurement else "fresh",
        "artifact_status": "audited_current_for_experiment_id",
    }
    write_json(manifest, output / "experiment_manifest.json")
    decision = {
        "experiment_id": experiment_id, "round_id": "round0_measurement_audit",
        "decision": "block_official" if not passed else "eligible_to_freeze",
        "final_label": final_label,
        "failed_gates": gates.loc[~gates.passed, "gate"].tolist(),
        "next_action": "fresh benchmark, full threshold curves, then A1-A5/G0-G5 screening",
    }
    write_json(decision, output / "round_decision.json")
    return {"manifest": manifest, "decision": decision, "gates": gates, "score": score}


def write_project_registry(project_root: str | Path = ".") -> dict[str, Any]:
    project_root = Path(project_root).resolve()
    base = project_root / "results" / "v3"
    experiments = []
    outputs = {base, *(path.parent for path in base.rglob("protocol_summary.json"))}
    for output in sorted(outputs, key=lambda path: str(path)):
        protocol_path = output / "protocol_summary.json"
        gate_path = output / "quality_gate_summary.json"
        if not protocol_path.exists() and not gate_path.exists():
            continue
        protocol = json.loads(protocol_path.read_text(encoding="utf-8-sig")) if protocol_path.exists() else {}
        gates = json.loads(gate_path.read_text(encoding="utf-8-sig")) if gate_path.exists() else {}
        experiment_id = protocol.get("experiment_id") or gates.get("experiment_id") or ("legacy-root-smoke" if output == base else output.name)
        status = "historical"
        if output.name == "development":
            status = "current_development_candidate"
        elif output.name == "official":
            status = "invalidated_by_measurement_audit"
            write_json({"experiment_id": experiment_id, "artifact_status": status, "reason": "Official was launched from an incomplete ablation gate and is not an official research baseline.", "preserve_artifacts": True}, output / "artifact_status.json")
        elif "round1-screening" in output.name:
            status = "completed_screening_evidence"
        elif "round0-fresh-benchmark" in output.name:
            status = "completed_measurement_evidence"
        elif "round2-g0-fresh" in output.name:
            status = "completed_diagnostic_evidence"
        invalidated = status == "invalidated_by_measurement_audit"
        experiments.append({"experiment_id": experiment_id, "path": str(output.relative_to(project_root)), "mode": "official" if output.name == "official" else "development" if output.name == "development" else "historical", "status": status, "final_label": "invalidated_not_official" if invalidated else gates.get("final_label"), "quality_gate_pass": False if invalidated else bool(gates.get("quality_gate_pass", False))})
    registry = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "authoritative_experiment_id": "v3-development-baseline-final",
        "project_state": "development_baseline_candidate",
        "official_research_baseline": None,
        "experiments": experiments,
    }
    write_json(registry, base / "experiment_registry.json")
    write_json(registry, base / "experiment_manifest.json")
    return registry


def decide_round1(output: str | Path) -> dict[str, Any]:
    """Apply the predeclared two-seed screening rules without tuning on official data."""
    output = Path(output)
    frames = [_read_csv(output / "ablation_results.csv"), _read_csv(output / "ga_component_ablation_results.csv")]
    frame = pd.concat([item for item in frames if len(item)], ignore_index=True)
    numeric = ["f2", "pr_auc", "recall", "precision", "fp", "fn", "actual_model_fits", "runtime_seconds"]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    summary = frame.groupby("ablation", as_index=False).agg(
        seeds=("seed", "nunique"), mean_f2=("f2", "mean"), mean_pr_auc=("pr_auc", "mean"),
        mean_recall=("recall", "mean"), mean_precision=("precision", "mean"),
        mean_fp=("fp", "mean"), mean_fn=("fn", "mean"),
        execution_fits=("actual_model_fits", "sum"), runtime_seconds=("runtime_seconds", "sum"),
    )
    current = summary[summary.ablation.eq("G5")].iloc[0]
    summary["delta_f2_vs_g5"] = summary.mean_f2 - current.mean_f2
    summary["delta_pr_auc_vs_g5"] = summary.mean_pr_auc - current.mean_pr_auc
    summary["delta_fp_vs_g5"] = summary.mean_fp - current.mean_fp
    summary["delta_fn_vs_g5"] = summary.mean_fn - current.mean_fn
    summary["metric_screen_pass"] = (summary.delta_f2_vs_g5.ge(.005) & summary.delta_pr_auc_vs_g5.ge(-.005))
    candidates = summary[summary.metric_screen_pass & ~summary.ablation.isin(["A0", "G5"])].sort_values(["mean_f2", "mean_pr_auc"], ascending=False)
    promoted = candidates.head(3).ablation.tolist()
    summary["decision"] = summary.ablation.map(lambda name: "promote" if name in promoted else "reference" if name == "G5" else "stop_or_hold")
    reasons = {
        "G0": "Promote: disabling adaptive mutation improved mean F2; diagnose seed interaction and diversity before confirmation.",
        "A4": "Promote: full chromosome with threshold gene improved F2/PR-AUC and FP/FN, but threshold instability needs diagnosis.",
        "A1": "Promote: C-only search is simpler, stable at threshold 0.5, and improved F2/PR-AUC over G5.",
        "G3": "Stop: same metric as G5 but disabling preprocessing cache incurred many fresh fits and dominant runtime.",
        "A3": "Stop: mean F2 fell by more than 0.02 versus G5.",
        "A2": "Hold: improved over G5 but is dominated by the simpler A1 on mean F2 and PR-AUC.",
    }
    summary["reason"] = summary.ablation.map(lambda name: reasons.get(name, "Hold: no material two-seed improvement over G5 or cost effect is confounded by safe cache reuse."))
    summary["cost_inference_valid"] = summary.execution_fits.gt(0)
    write_csv(summary, output / "screening_decision.csv")

    budget = _read_csv(output / "candidate_budget_results.csv")
    paired = budget.pivot_table(index=["seed", "outer_fold"], columns="method", values="f2") if len(budget) else pd.DataFrame()
    random_wins = int((paired.get("random_search", pd.Series(dtype=float)) > paired.get("ga_v3", pd.Series(dtype=float))).sum()) if len(paired) else 0
    threshold = _read_csv(output / "threshold_analysis.csv")
    promoted_thresholds = {
        name: sorted(pd.to_numeric(threshold.loc[threshold.ablation.eq(name), "selected_threshold"], errors="coerce").dropna().round(6).tolist())
        for name in promoted if "ablation" in threshold
    }
    decision = {
        "experiment_id": json.loads((output / "experiment_config.json").read_text(encoding="utf-8-sig"))["experiment_id"],
        "round_id": "round1_screening", "decision": "promote_to_round2_diagnosis",
        "promoted_hypotheses": promoted,
        "hypothesis_details": {
            "G0": "Test whether adaptive mutation hurts early small-budget search; change only adaptive mutation.",
            "A4": "Test threshold-as-gene versus inner-OOF threshold under identical full search space.",
            "A1": "Test whether the effective signal is mostly C and whether smaller search space is more efficient.",
        },
        "random_search_wins": random_wins, "paired_contexts": int(len(paired)),
        "promoted_thresholds": promoted_thresholds,
        "official_blocked": True,
        "next_action": "Round 2: diagnose G0, A4 and A1 one factor at a time; do not run official.",
        "limitations": [
            "Only two screening seeds; no final scientific claim.",
            "Cost comparisons for zero-fit component rows are invalid because exact fitness cache reuse was intentional.",
            "Outer metrics are screening evidence and must not be used for further candidate tuning beyond the predeclared promote rules.",
        ],
    }
    write_json(decision, output / "round_decision.json")
    return decision

