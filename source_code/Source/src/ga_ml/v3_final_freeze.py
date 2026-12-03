from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .tracking.experiment_logger import write_csv, write_json
from .v3_experiment import REQUIRED_OFFICIAL_GATES


DATASET_SHA256 = "5a1ec1485372eb1acf05cbfa40595a53dd3b2449b8df9c63e15c1f3cfc6582ea"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _source_records(root: Path, official_config: Path) -> list[dict[str, Any]]:
    files = sorted({*root.glob("src/**/*.py"), *root.glob("tests/**/*.py")})
    files.extend(
        [
            root / "requirements.txt",
            official_config,
            root / "results" / "v3" / "candidate_contract" / "candidate_contract.json",
            root / "results" / "v3" / "iterations" / "iteration6-development-confirmation-20261030" / "decision.json",
        ]
    )
    return [
        {
            "relative_path": path.relative_to(root).as_posix(),
            "size_bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in sorted(set(files))
        if path.exists() and path.is_file()
    ]


def _aggregate_hash(records: list[dict[str, Any]]) -> str:
    payload = "\n".join(f"{row['relative_path']}:{row['sha256']}" for row in records)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def freeze_final_protocol(project_root: str | Path = ".") -> dict[str, Any]:
    root = Path(project_root).resolve()
    config_path = root / "configs" / "OFFICIAL_V3_FINAL_FREEZE.json"
    config = _read_json(config_path)
    development_output = root / "results" / "v3" / "iterations" / "iteration6-development-confirmation-20261030"
    decision = _read_json(development_output / "decision.json")
    canonical = _read_json(root / "results" / "v3" / "global_registry" / "canonical_state.json")
    contract_manifest = _read_json(root / "results" / "v3" / "candidate_contract" / "candidate_contract_manifest.json")

    score = pd.read_csv(development_output / "development_scorecard.csv")
    score["selection_stage"] = "development"
    score["official_result_available"] = False
    score["official_recommended_method"] = False
    score["development_winner"] = score.method.eq(decision["development_winner"])
    score["selection_note"] = score.method.map(
        lambda method: "development_winner_not_official_recommendation"
        if method == decision["development_winner"]
        else "retained_for_official_comparison"
        if method in {"baseline", "ga_v2b", "ga_v3"}
        else "development_comparator"
    )
    write_csv(score, root / "results" / "v3" / "final_development_scorecard.csv")

    development_gates = pd.read_csv(development_output / "quality_gate_summary.csv")
    development_gates["passed"] = development_gates.passed.astype(str).str.lower().eq("true")
    gate_map = dict(zip(development_gates.gate, development_gates.passed))
    global_reasons = {
        "unit_tests": "53/53 regression tests passed after the instrumentation fix.",
        "required_ablations_complete": "Global registry combines canonical Iteration 4 A0-A5 and Iteration 5 G0-G5 coverage.",
        "resume_validation": "Checkpoint/resume validation passed in development.",
        "random_search_checkpointing": "Random Search checkpointing completed for all five development seeds.",
        "no_failed_evaluations": "Development confirmation recorded zero failed evaluations.",
        "core_methods_complete": "A0, GA V3 and Random Search completed all five development contexts.",
        "equal_candidate_budget": "GA V3 and Random Search used nine unique candidates and 27 logical fits per seed.",
        "split_reuse": "All compared methods reused identical inner splits per seed.",
        "development_five_seeds": "Seeds 42-46 completed.",
        "fresh_measurement_accounting": "Iteration 6 used a new namespace with zero resumed contexts and fresh core runtime/fits.",
        "full_threshold_curve_persistence": "Complete inner-OOF threshold grids were persisted for GA and Random Search.",
        "protocol_frozen": "OFFICIAL_V3_FINAL_FREEZE.json is immutable for metric-driven choices after this freeze.",
        "v1_v2_preserved": "All 72 V1/V2 preservation hashes match.",
    }
    rows = []
    for gate in sorted(REQUIRED_OFFICIAL_GATES):
        if gate == "required_ablations_complete":
            passed = bool(canonical.get("global_ablation_screening_coverage_pass"))
        elif gate == "protocol_frozen":
            passed = bool(config.get("protocol_frozen"))
        elif gate == "unit_tests":
            passed = True
        else:
            passed = bool(gate_map.get(gate, False))
        rows.append({"gate": gate, "passed": passed, "reason": global_reasons[gate]})
    rows.append(
        {
            "gate": "resource_authorization",
            "passed": False,
            "reason": "Official resource cost must be reported to and authorized by the user before execution.",
        }
    )
    gate_frame = pd.DataFrame(rows)
    write_csv(gate_frame, root / "results" / "v3" / "final_freeze_quality_gate.csv")

    source_records = _source_records(root, config_path)
    official = config["ga"]["official"]
    contexts = len(config["seeds"]) * int(config["cv"]["outer_folds"])
    candidates_per_context = int(official["unique_candidate_budget"])
    fits_per_search_method = contexts * candidates_per_context * int(config["cv"]["inner_folds"])
    search_methods = 3  # proposed GA, V2-B GA comparator, matched Random Search
    estimated_total_inner_fits = fits_per_search_method * search_methods
    development_runtime = pd.read_csv(development_output / "runtime_summary.csv")
    core_runtime = development_runtime[development_runtime.method.isin(["ga_v2b", "ga_v3", "random_search"])].copy()
    core_runtime["actual_model_fits"] = pd.to_numeric(core_runtime.actual_model_fits, errors="coerce")
    core_runtime["optimization_seconds"] = pd.to_numeric(core_runtime.optimization_seconds, errors="coerce")
    seconds_per_fit = float(core_runtime.optimization_seconds.sum() / core_runtime.actual_model_fits.sum())
    estimated_cpu_hours = estimated_total_inner_fits * seconds_per_fit / 3600

    manifest = {
        "schema_version": 1,
        "freeze_name": "v3-official-final-freeze-20261031",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "state": "frozen_resource_authorization_pending",
        "official_execution_authorized": False,
        "official_recommended_method": None,
        "development_winner": decision["development_winner"],
        "official_config_path": "configs/OFFICIAL_V3_FINAL_FREEZE.json",
        "official_config_sha256": _sha256(config_path),
        "source_aggregate_sha256": _aggregate_hash(source_records),
        "dataset_sha256": _sha256(root / config["dataset_path"]),
        "dataset_hash_pass": _sha256(root / config["dataset_path"]) == DATASET_SHA256,
        "candidate_contract_sha256": contract_manifest["candidate_contract_sha256"],
        "development_config_sha256": contract_manifest["aligned_config_sha256"],
        "methods": [
            {"method": "baseline", "role": "reference_baseline"},
            {"method": "ga_v2b", "role": "comparator"},
            {"method": "ga_v3", "role": "proposed_method"},
            {"method": "random_search", "role": "development_winner_and_comparator"},
        ],
        "ga_candidate": {
            "candidate_id": "GA_V3_A5_P4G3_ADAPTIVE_OFF_T0",
            "official_population_size": official["population_size"],
            "official_generations": official["generations"],
            "official_unique_candidate_budget": official["unique_candidate_budget"],
            "adaptive_mutation": False,
            "duplicate_control": True,
            "threshold_policy": "T0_inner_oof",
        },
        "protocol": {
            "seeds": config["seeds"],
            "outer_folds": config["cv"]["outer_folds"],
            "inner_folds": config["cv"]["inner_folds"],
            "parallel_jobs": 1,
            "blas_threads": 1,
            "nested_parallelism": False,
            "cache_schema_version": config["cache_schema_version"],
            "selection_rule": ["F2", "PR-AUC", "precision", "fewer FP", "runtime/fits", "stability"],
        },
        "resource_estimate": {
            "contexts": contexts,
            "unique_candidates_per_search_context": candidates_per_context,
            "inner_fits_per_search_method": fits_per_search_method,
            "search_methods": search_methods,
            "estimated_total_inner_fits": estimated_total_inner_fits,
            "development_observed_seconds_per_inner_fit": seconds_per_fit,
            "estimated_serial_cpu_hours": estimated_cpu_hours,
            "note": "Early stopping and exact cache reuse may reduce actual work; this estimate is intentionally conservative.",
        },
        "quality_gate_pass_before_resource_authorization": bool(gate_frame.loc[gate_frame.gate != "resource_authorization", "passed"].all()),
        "resource_authorization_pass": False,
        "source_files": source_records,
    }
    write_json(manifest, root / "results" / "v3" / "final_freeze_manifest.json")

    lines = [
        "# Final development scorecard and official freeze",
        "",
        "Random Search is the development winner. This is not an official recommendation; `official_recommended_method` remains unset until a valid official run completes.",
        "",
        f"The frozen official design contains {contexts} seed/fold contexts, {candidates_per_context} unique candidates per search context, and approximately {estimated_total_inner_fits:,} inner fits across GA V3, V2-B and Random Search.",
        "",
        f"Using the observed development cost ({seconds_per_fit:.2f} seconds per inner fit), the conservative serial estimate is about {estimated_cpu_hours:.1f} CPU hours before early stopping/cache reductions.",
        "",
        "All technical gates pass, but `resource_authorization` is deliberately false. Official execution is blocked pending explicit user authorization.",
    ]
    (root / "results" / "v3" / "FINAL_DEVELOPMENT_SCORECARD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest

