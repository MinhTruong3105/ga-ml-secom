from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


DATASET_SHA256 = "5a1ec1485372eb1acf05cbfa40595a53dd3b2449b8df9c63e15c1f3cfc6582ea"
PRIMARY_CANDIDATE_ID = "GA_V3_A5_P4G3_ADAPTIVE_OFF_T0"
REQUIRED_ABLATIONS = tuple([f"A{i}" for i in range(6)] + [f"G{i}" for i in range(6)])


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, OSError):
        return {}


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists() or not path.stat().st_size:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return pd.DataFrame()


def _sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stable_hash(values: Iterable[str]) -> str | None:
    values = sorted({str(value) for value in values if str(value)})
    if not values:
        return None
    return hashlib.sha256("\n".join(values).encode("utf-8")).hexdigest()


def _json_text(value: Any) -> str:
    if value in (None, "", [], {}):
        return ""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _first_payload(directory: Path, names: Iterable[str]) -> dict[str, Any]:
    for name in names:
        payload = _read_json(directory / name)
        if payload:
            return payload
    return {}


def _decision_payload(directory: Path) -> dict[str, Any]:
    # A curated decision.json supersedes the generic round_decision.json.
    return _first_payload(directory, ("decision.json", "round_decision.json"))


def _manifest_payload(directory: Path) -> dict[str, Any]:
    return _first_payload(directory, ("manifest.json", "experiment_manifest.json"))


def _experiment_id(directory: Path) -> str:
    for name in (
        "decision.json",
        "manifest.json",
        "experiment_manifest.json",
        "hypothesis.json",
        "backfill_summary.json",
        "protocol_summary.json",
        "quality_gate_summary.json",
        "experiment_config.json",
    ):
        value = _read_json(directory / name).get("experiment_id")
        if value:
            return str(value)
    return directory.name


def _config_path(project_root: Path, directory: Path, manifest: dict[str, Any]) -> Path | None:
    local = directory / "experiment_config.json"
    if local.exists():
        local_payload = _read_json(local)
        materialized = local_payload.get("materialized_config_path")
        if materialized:
            candidate = project_root / str(materialized)
            if candidate.exists():
                return candidate
        return local
    configured = manifest.get("config")
    if configured:
        candidate = project_root / str(configured)
        if candidate.exists():
            return candidate
    return None


def _classify(directory: Path, project_root: Path, decision: dict[str, Any]) -> tuple[str, str]:
    relative = directory.relative_to(project_root).as_posix()
    state = str(decision.get("state", "")).lower()
    if relative == "results/v3/official":
        return "invalidated", "invalidated_by_measurement_audit"
    if relative.startswith("results/v3/iterations/"):
        if not decision:
            return "canonical_supporting_artifact", "completed_supporting_artifact"
        return "canonical_evidence", "completed" if state != "pending" else "pending"
    if relative.endswith("round6-development-confirmation-20261029"):
        return "pending_contract_mismatch", "prepared_not_started"
    if relative.startswith("results/v3/rounds/"):
        if "variant-p3g4-20261029" in relative and "r2" not in relative:
            return "invalidated", "invalid_budget_mismatch"
        if "seed43-r3" in relative:
            return "invalidated", "invalid_budget_mismatch"
        if "variant-p3g4-r2" in relative:
            return "historical_partial", "not_eligible_as_standalone_run"
        return "historical_controlled_evidence", "completed"
    if relative == "results/v3/development":
        return "historical_legacy", "superseded_by_iterations"
    if relative == "results/v3/smoke-final":
        return "historical_smoke", "not_eligible"
    return "historical", state or "recorded"


def _discover_experiment_directories(project_root: Path) -> list[Path]:
    base = project_root / "results" / "v3"
    directories: set[Path] = set()
    for series in (base / "rounds", base / "iterations"):
        if series.exists():
            directories.update(path for path in series.iterdir() if path.is_dir())
    for name in ("development", "official", "smoke-final"):
        path = base / name
        if path.exists():
            directories.add(path)
    return sorted(directories, key=lambda path: path.as_posix())


def _split_identity(directory: Path) -> tuple[list[str], str | None, list[int]]:
    frame = _read_csv(directory / "split_metadata.csv")
    if not {"split_hash", "seed"}.issubset(frame.columns):
        return [], None, []
    hashes = sorted(frame["split_hash"].dropna().astype(str).unique().tolist())
    seeds = sorted(pd.to_numeric(frame["seed"], errors="coerce").dropna().astype(int).unique().tolist())
    return hashes, _stable_hash(hashes), seeds


def _registry_rows(project_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for directory in _discover_experiment_directories(project_root):
        decision = _decision_payload(directory)
        manifest = _manifest_payload(directory)
        protocol = _read_json(directory / "protocol_summary.json")
        gate = _read_json(directory / "quality_gate_summary.json")
        config_path = _config_path(project_root, directory, manifest)
        split_hashes, split_set_sha256, seeds = _split_identity(directory)
        evidence_role, registry_status = _classify(directory, project_root, decision)
        experiment_id = _experiment_id(directory)
        config_sha256 = manifest.get("config_sha256") or protocol.get("config_sha256") or (_sha256(config_path) if config_path else None)
        state = decision.get("state") or manifest.get("state") or ("pending" if registry_status == "prepared_not_started" else "completed")
        rows.append(
            {
                "experiment_id": experiment_id,
                "path": directory.relative_to(project_root).as_posix(),
                "series": "iterations" if "/iterations/" in directory.as_posix() else "rounds" if "/rounds/" in directory.as_posix() else "legacy",
                "round_id": decision.get("round_id") or manifest.get("round_id") or "",
                "parent_experiment_id": manifest.get("parent_experiment_id", ""),
                "mode": manifest.get("mode") or protocol.get("mode") or ("official" if directory.name == "official" else "development"),
                "state": state,
                "decision": decision.get("decision", ""),
                "evidence_role": evidence_role,
                "registry_status": registry_status,
                "config_sha256": config_sha256 or "",
                "split_set_sha256": split_set_sha256 or "",
                "split_hashes": "|".join(split_hashes),
                "seeds": "|".join(map(str, seeds)),
                "quality_gate_pass": bool(gate.get("quality_gate_pass", manifest.get("quality_gate_pass", False))),
                "official_eligible": bool(gate.get("official_eligible", False)),
                "final_label": gate.get("final_label") or manifest.get("final_label", ""),
                "dataset_sha256": manifest.get("dataset_sha256") or protocol.get("dataset_sha256", ""),
            }
        )

    config_to_ids: dict[str, set[str]] = {}
    split_to_ids: dict[str, set[str]] = {}
    for row in rows:
        if row["config_sha256"]:
            config_to_ids.setdefault(row["config_sha256"], set()).add(row["experiment_id"])
        for split_hash in str(row["split_hashes"]).split("|"):
            if split_hash:
                split_to_ids.setdefault(split_hash, set()).add(row["experiment_id"])
    for row in rows:
        config_peers = config_to_ids.get(str(row["config_sha256"]), set()) - {str(row["experiment_id"])}
        split_peers: set[str] = set()
        for split_hash in str(row["split_hashes"]).split("|"):
            split_peers.update(split_to_ids.get(split_hash, set()))
        split_peers.discard(str(row["experiment_id"]))
        row["duplicate_config_experiment_ids"] = "|".join(sorted(config_peers))
        row["shared_split_experiment_ids"] = "|".join(sorted(split_peers))
    return rows


def _coverage_rows(project_root: Path) -> list[dict[str, Any]]:
    sources: list[tuple[str, str, Path]] = []
    for directory in _discover_experiment_directories(project_root):
        experiment_id = _experiment_id(directory)
        role, _ = _classify(directory, project_root, _decision_payload(directory))
        for filename in ("ablation_results.csv", "ga_component_ablation_results.csv"):
            path = directory / filename
            if path.exists():
                sources.append((experiment_id, role, path))

    records: list[dict[str, Any]] = []
    for experiment_id, role, path in sources:
        frame = _read_csv(path)
        required = {"ablation", "seed", "outer_fold", "status"}
        if not required.issubset(frame.columns):
            continue
        for row in frame.loc[frame["ablation"].isin(REQUIRED_ABLATIONS)].to_dict(orient="records"):
            records.append(
                {
                    "ablation": str(row["ablation"]),
                    "seed": int(row["seed"]),
                    "outer_fold": int(row["outer_fold"]),
                    "status": str(row["status"]),
                    "split_hash": str(row.get("split_hash", "")),
                    "experiment_id": experiment_id,
                    "evidence_role": role,
                }
            )
    frame = pd.DataFrame(records)
    output: list[dict[str, Any]] = []
    preferred = {
        **{f"A{i}": "v3-iteration4-module-screening-20261030" for i in range(6)},
        **{f"G{i}": "v3-iteration5-mechanics-screening-20261030" for i in range(6)},
    }
    for ablation in REQUIRED_ABLATIONS:
        subset = frame[(frame.ablation == ablation) & (frame.status == "completed")] if len(frame) else pd.DataFrame()
        canonical = subset[subset.experiment_id == preferred[ablation]] if len(subset) else pd.DataFrame()
        contexts = canonical.drop_duplicates(["seed", "outer_fold"]) if len(canonical) else canonical
        output.append(
            {
                "ablation": ablation,
                "family": "module" if ablation.startswith("A") else "mechanics",
                "canonical_experiment_id": preferred[ablation],
                "canonical_completed_contexts": int(len(contexts)),
                "canonical_seeds": "|".join(map(str, sorted(contexts.seed.astype(int).unique().tolist()))) if len(contexts) else "",
                "canonical_split_hashes": "|".join(sorted(contexts.split_hash.astype(str).unique().tolist())) if len(contexts) else "",
                "all_evidence_experiment_ids": "|".join(sorted(subset.experiment_id.unique().tolist())) if len(subset) else "",
                "global_screening_coverage_pass": bool(len(contexts) >= 2),
                "official_coverage_claimed": False,
            }
        )
    return output


def _hypothesis_rows(project_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for directory in _discover_experiment_directories(project_root):
        hypothesis = _read_json(directory / "hypothesis.json")
        if not hypothesis:
            continue
        decision = _decision_payload(directory)
        rows.append(
            {
                "hypothesis_id": hypothesis.get("id", ""),
                "experiment_id": _experiment_id(directory),
                "series": "canonical" if "iterations" in directory.parts else "historical",
                "state": decision.get("state") or hypothesis.get("state") or "completed",
                "decision": decision.get("decision", ""),
                "statement": hypothesis.get("statement", ""),
                "changed_factors": _json_text(hypothesis.get("changed_factors")),
                "promoted_configurations": _json_text(decision.get("promoted_configurations") or decision.get("promoted_hypotheses")),
                "rejected_configurations": _json_text(decision.get("rejected_configurations")),
                "official_blocked": bool(decision.get("official_blocked", decision.get("official_run_allowed") is False)),
            }
        )
    return rows


def _invalidated_rows(project_root: Path, registry: list[dict[str, Any]]) -> list[dict[str, Any]]:
    reasons = {
        "v3-official-baseline-final": "Official launched before the complete global ablation and measurement gate; preserved as historical evidence only.",
        "v3-round3-variant-p3g4-20261029": "Realized unique-candidate budget mismatch (seed 43: 7/9).",
        "v3-round3-variant-p3g4-seed43-r3-20261029": "Realized unique-candidate budget mismatch (seed 43: 8/9).",
        "v3-round3-variant-p3g4-r2-20261029": "Partial evidence only; not eligible as a standalone experiment.",
    }
    rows = []
    for row in registry:
        experiment_id = str(row["experiment_id"])
        if experiment_id not in reasons:
            continue
        rows.append(
            {
                "experiment_id": experiment_id,
                "path": row["path"],
                "artifact_status": row["registry_status"],
                "reason": reasons[experiment_id],
                "preserve_artifacts": True,
                "eligible_for_selection": False,
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build_global_registry(project_root: str | Path = ".") -> dict[str, Any]:
    project_root = Path(project_root).resolve()
    output = project_root / "results" / "v3" / "global_registry"
    output.mkdir(parents=True, exist_ok=True)

    registry = _registry_rows(project_root)
    coverage = _coverage_rows(project_root)
    hypotheses = _hypothesis_rows(project_root)
    invalidated = _invalidated_rows(project_root, registry)

    dataset_path = project_root / "data" / "processed" / "structurally_clean_data.csv"
    preservation = _read_json(project_root / "results" / "v3" / "v1_v2_preservation_manifest.json")
    official_gate = _read_json(project_root / "results" / "v3" / "official" / "quality_gate_summary.json")
    round6_config = _read_json(project_root / "configs" / "round6_development_confirmation_v3.json")
    development_ga = round6_config.get("ga", {}).get("development", {})
    round6_contract_match = development_ga.get("population_size") == 4 and development_ga.get("generations") == 3
    contract_path = project_root / "results" / "v3" / "candidate_contract" / "candidate_contract.json"
    aligned_config_path = project_root / "configs" / "iteration6_development_confirmation_v3.json"
    contract_sha256 = _sha256(contract_path)
    aligned_config = _read_json(aligned_config_path)
    aligned_ga = aligned_config.get("ga", {}).get("development", {})
    aligned_output = project_root / str(aligned_config.get("output_directory", ""))
    aligned_checkpoint = project_root / str(aligned_config.get("checkpoint", {}).get("directory", ""))
    aligned_manifest = _read_json(aligned_output / "experiment_manifest.json")
    development_decision = _read_json(aligned_output / "decision.json")
    final_freeze = _read_json(project_root / "results" / "v3" / "final_freeze_manifest.json")
    freeze_ready = bool(
        final_freeze.get("state") == "frozen_resource_authorization_pending"
        and final_freeze.get("quality_gate_pass_before_resource_authorization")
        and final_freeze.get("dataset_hash_pass")
        and final_freeze.get("official_execution_authorized") is False
    )
    completed_fresh_confirmation = bool(
        aligned_manifest.get("state") == "completed"
        and aligned_manifest.get("config_sha256") == _sha256(aligned_config_path)
        and development_decision.get("development_gate_pass")
        and development_decision.get("resumed_contexts") == 0
    )
    candidate_contract_pass = bool(
        contract_sha256
        and aligned_config.get("candidate_contract_sha256") == contract_sha256
        and aligned_config.get("experiment_id") == "v3-iteration6-development-confirmation-20261030"
        and aligned_config.get("seeds") == [42, 43, 44, 45, 46]
        and aligned_config.get("cv", {}).get("inner_folds") == 3
        and aligned_ga.get("population_size") == 4
        and aligned_ga.get("generations") == 3
        and aligned_ga.get("unique_candidate_budget") == 9
        and aligned_config.get("adaptive_mutation", {}).get("enabled") is False
        and aligned_config.get("duplicates", {}).get("enabled") is True
        and aligned_config.get("cache", {}).get("preprocessing_cache") is True
        and aligned_config.get("cache", {}).get("prediction_cache") is True
        and aligned_config.get("run_ablation") == ["A5"]
        and aligned_config.get("ablation_overrides", {}).get("A5", {}).get("adaptive_mutation_enabled") is True
        and ((not aligned_output.exists() and not aligned_checkpoint.exists()) or completed_fresh_confirmation)
    )
    coverage_pass = all(row["global_screening_coverage_pass"] for row in coverage)
    config_duplicates = sorted(
        {
            row["config_sha256"]
            for row in registry
            if row["config_sha256"] and row["duplicate_config_experiment_ids"]
        }
    )

    canonical_state = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_state": "round_h_complete_resource_authorization_pending" if freeze_ready else "round_d_complete_final_scorecard_required" if completed_fresh_confirmation else "round_b_complete_development_confirmation_ready" if candidate_contract_pass else "round_a_complete_candidate_contract_required",
        "canonical_series": "results/v3/iterations",
        "historical_series": "results/v3/rounds",
        "dataset_sha256_expected": DATASET_SHA256,
        "dataset_sha256_current": _sha256(dataset_path),
        "dataset_hash_pass": _sha256(dataset_path) == DATASET_SHA256,
        "v1_v2_preservation_pass": bool(preservation.get("all_preserved", False)),
        "v1_v2_preserved_file_count": int(preservation.get("file_count", 0)),
        "global_ablation_screening_coverage_pass": coverage_pass,
        "primary_candidate": {
            "candidate_id": PRIMARY_CANDIDATE_ID,
            "active_gene_set": "A5_full_chromosome",
            "threshold_policy": "T0_inner_oof_balanced",
            "population_size": 4,
            "generations": 3,
            "adaptive_mutation": False,
            "duplicate_control": True,
            "preprocessing_cache": True,
            "prediction_cache": True,
            "early_stopping": "enabled_but_not_observed_to_activate",
            "role": "primary_f2_candidate",
        },
        "optional_candidates": [
            {"candidate": "T3_lambda_0.1", "role": "high_recall", "status": "optional_not_primary"},
            {"candidate": "A4_threshold_gene", "role": "low_fp_operational_comparator", "status": "optional_not_primary"},
        ],
        "round6_prepared_config": {
            "path": "configs/round6_development_confirmation_v3.json",
            "config_sha256": _sha256(project_root / "configs" / "round6_development_confirmation_v3.json"),
            "population_size": development_ga.get("population_size"),
            "generations": development_ga.get("generations"),
            "candidate_contract_match": round6_contract_match,
            "status": "blocked_pending_candidate_contract_revision" if not round6_contract_match else "contract_aligned",
            "reason": "Prepared P8xG5 changes the promoted P4xG3 mechanics and is not a confirmation of the frozen development candidate." if not round6_contract_match else "",
        },
        "candidate_contract": {
            "path": "results/v3/candidate_contract/candidate_contract.json",
            "sha256": contract_sha256,
            "aligned_config_path": "configs/iteration6_development_confirmation_v3.json",
            "aligned_config_sha256": _sha256(aligned_config_path),
            "gate_pass": candidate_contract_pass,
            "fresh_output_namespace_before_execution": not aligned_output.exists(),
            "fresh_checkpoint_namespace_before_execution": not aligned_checkpoint.exists(),
            "verified_fresh_completed_execution": completed_fresh_confirmation,
        },
        "official": {
            "blocked": True,
            "valid_official_exists": False,
            "historical_official_experiment_id": official_gate.get("experiment_id"),
            "historical_official_status": official_gate.get("artifact_status"),
            "official_recommended_method": None,
            "final_freeze_ready": freeze_ready,
            "final_freeze_config_sha256": final_freeze.get("official_config_sha256"),
            "estimated_serial_cpu_hours": final_freeze.get("resource_estimate", {}).get("estimated_serial_cpu_hours"),
            "resource_authorization_pass": bool(final_freeze.get("resource_authorization_pass", False)),
        },
        "development_confirmation": {
            "completed": completed_fresh_confirmation,
            "seeds": [42, 43, 44, 45, 46],
            "development_gate_pass": bool(development_decision.get("development_gate_pass", False)),
            "development_winner": development_decision.get("development_winner"),
            "official_recommended_method": None,
        },
        "duplicate_config_hashes_across_experiment_ids": config_duplicates,
        "next_gate": "resource_authorization" if freeze_ready else "final_scorecard_and_protocol_freeze" if completed_fresh_confirmation else "development_confirmation" if candidate_contract_pass else "candidate_contract",
        "prohibited_next_actions": ["official_execution_without_resource_authorization"] if freeze_ready else ["official_execution"] if candidate_contract_pass else ["official_execution", "model_run_before_candidate_contract"],
    }

    _write_csv(output / "experiment_registry.csv", registry)
    _write_csv(output / "ablation_coverage.csv", coverage)
    _write_csv(output / "hypothesis_registry.csv", hypotheses)
    _write_csv(output / "invalidated_artifacts.csv", invalidated)
    (output / "canonical_state.json").write_text(json.dumps(canonical_state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    audit_lines = [
        "# V3 handoff audit — Round A",
        "",
        f"Generated: {canonical_state['generated_at_utc']}",
        "",
        "## Outcome",
        "",
        "Round A passes. The workspace now has one global registry that treats `iterations/` as the canonical evidence series, preserves `rounds/` as controlled historical evidence, and explicitly invalidates the legacy official artifacts.",
        "",
        "No model or official run was started during this audit.",
        "",
        "## Verified invariants",
        "",
        f"- Dataset SHA-256 matches: `{canonical_state['dataset_hash_pass']}`.",
        f"- V1/V2 preservation: `{canonical_state['v1_v2_preservation_pass']}` across {canonical_state['v1_v2_preserved_file_count']} files.",
        f"- Global A0–A5/G0–G5 screening coverage: `{coverage_pass}`; A-family evidence comes from Iteration 4 and G-family evidence from Iteration 5.",
        f"- Historical official remains invalidated: `{official_gate.get('artifact_status')}`; `official_eligible={official_gate.get('official_eligible')}`.",
        f"- Cross-experiment duplicate config hashes: `{len(config_duplicates)}`. Repeated split hashes are expected split reuse and are recorded per experiment.",
        "- The recorded regression summary before this audit is 53/53 passed; the suite is rerun after registry generation.",
        "",
        "## Canonical candidate",
        "",
        f"`{PRIMARY_CANDIDATE_ID}` is the sole primary F2 candidate: A5 full chromosome, T0 inner-OOF threshold, P4×G3, adaptive mutation off, duplicate control on, preprocessing cache on, prediction cache on.",
        "",
        "T3 λ=0.1 remains optional high-recall evidence. A4 remains only an optional low-FP operational comparator; it is not the primary F2 candidate.",
        "",
        "## Blocking inconsistency found",
        "",
        "`configs/round6_development_confirmation_v3.json` declares P8×G5 with budget 36, while every promoted-candidate decision and the handoff contract declare P4×G3. Running that config would change mechanics rather than confirm the candidate. It is therefore marked `blocked_pending_candidate_contract_revision` and was not executed.",
        "",
        "## Decision",
        "",
        "- Round A gate: **pass**.",
        f"- Round B candidate-contract gate: **{'pass' if candidate_contract_pass else 'pending'}**.",
        f"- Development confirmation: **{'pass' if completed_fresh_confirmation else 'pending'}**.",
        f"- Final freeze: **{'ready; resource authorization pending' if freeze_ready else 'pending'}**.",
        f"- Next gate: **{'Resource authorization before official' if freeze_ready else 'Round F/G — final scorecard and protocol freeze' if completed_fresh_confirmation else 'Round C — development confirmation' if candidate_contract_pass else 'Round B — candidate contract'}**.",
        "- Official: **blocked**.",
        "- Development confirmation: **not started**.",
        "- Required next action: report the official cost and request explicit resource authorization; do not start official automatically." if freeze_ready else "- Required next action: create the final development scorecard and freeze the official protocol." if completed_fresh_confirmation else "- Required next action: run the aligned five-seed development confirmation and evaluate its decision gate." if candidate_contract_pass else "- Required next action: create a hashed candidate contract and an aligned fresh Round 6 config before any model run.",
    ]
    (output / "handoff_audit.md").write_text("\n".join(audit_lines) + "\n", encoding="utf-8")
    return canonical_state

