from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd

from .data.loader import load_dataset
from .data.split import make_inner_splits, make_outer_splits
from .optimization.chromosome import Chromosome
from .tracking.experiment_logger import ensure_output_dir, write_csv, write_json
from .v2_engine import V2FitnessEvaluator, split_hash, stable_hash
from .v2_experiment import _outer
from .v3_checkpoint import CheckpointIdentity, CheckpointStore, sha256_json
from .v3_experiment import ablation_specs, storage_preflight
from .v3_protocol import paired_comparisons, statistical_summary
from .v3_search import run_ga_v3_checkpointed, run_random_v3_checkpointed


def load_final_config(path: str | Path) -> dict[str,Any]:
    source=Path(path).resolve(); config=json.loads(source.read_text(encoding="utf-8-sig")); root=source.parent.parent
    for key in ("dataset_path","output_directory","checkpoint_directory","stage2_decision_path","stage3_decision_path","stage3_budget_decision_path"):
        value=Path(config[key]); config[key]=str(value if value.is_absolute() else (root/value).resolve())
    config["_config_path"]=str(source); return config


def _sha(path: str | Path) -> str: return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _validate_freeze(config: dict[str,Any]) -> dict[str,Any]:
    stage2=json.loads(Path(config["stage2_decision_path"]).read_text(encoding="utf-8"))
    stage3=json.loads(Path(config["stage3_decision_path"]).read_text(encoding="utf-8"))
    budget=json.loads(Path(config["stage3_budget_decision_path"]).read_text(encoding="utf-8"))
    gates={"stage2_pass":bool(stage2.get("stage2_pass")),"stage2_mechanics":stage2.get("winner")=="crossover_high_90",
        "stage3_pass":bool(stage3.get("stage3_pass")),"stage3_budget":int(budget.get("confirmation_budget",-1))==int(config.get("frozen_confirmation_budget",config["candidate_budget"])),
        "frozen_crossover":float(config["ga_mechanics"]["crossover_rate"])==.9}
    if not all(gates.values()): raise RuntimeError(f"Stage 4 freeze prerequisites failed: {gates}")
    return {"state":"frozen","gates":gates,"stage2_decision_sha256":_sha(config["stage2_decision_path"]),
        "stage3_decision_sha256":_sha(config["stage3_decision_path"]),"stage3_budget_decision_sha256":_sha(config["stage3_budget_decision_path"]),
        "config_sha256":_sha(config["_config_path"]),"dataset_sha256":_sha(config["dataset_path"]),
        "claim_scope":"final_project_nested_cv_confirmation_not_external_validation"}


def _path(output: Path, fold: int, method: str, suffix="json") -> Path:
    return output/"snapshots"/f"outer-{fold}"/f"{method}.{suffix}"


def _read(path: Path, config_hash: str, split: str) -> dict[str,Any] | None:
    if not path.exists(): return None
    value=json.loads(path.read_text(encoding="utf-8"))
    if value.get("config_hash")!=config_hash or value.get("split_hash")!=split: raise RuntimeError(f"Final snapshot mismatch: {path}")
    return value


def _method_contract(config: dict[str,Any], method: str, locked: dict[str,Any]) -> dict[str,Any]:
    return {"method":method,"candidate_budget":config["candidate_budget"],"mechanics":config["ga_mechanics"] if method=="ga_v3" else "matched_random_search" if method=="random_search" else "fixed_reference",
        "space":config["search_space"],"model":config["model"],"fitness":config["fitness"],"threshold":config["threshold"],"locked":locked,"inner_folds":config["inner_folds"]}


def _run_method(config: dict[str,Any], output: Path, store: CheckpointStore, data, train_idx, test_idx, fold: int, method: str) -> dict[str,Any]:
    Xtr=data.X.iloc[train_idx].reset_index(drop=True); ytr=data.y.iloc[train_idx].reset_index(drop=True)
    Xte=data.X.iloc[test_idx].reset_index(drop=True); yte=data.y.iloc[test_idx].reset_index(drop=True)
    split_seed=int(config["outer_seed"])+fold; inner=make_inner_splits(ytr,int(config["inner_folds"]),split_seed,True); split=split_hash(inner)
    specs,fixed=ablation_specs(); locked={key:value for key,value in fixed.items() if key not in specs["G5"]["free"]}
    contract=_method_contract(config,method,locked); config_hash=sha256_json(contract); target=_path(output,fold,method)
    existing=_read(target,config_hash,split)
    if existing is not None: return existing
    identity_hash=stable_hash({"dataset":config["dataset_path"],"outer_seed":config["outer_seed"],"fold":fold,"train":train_idx.tolist()})[:24]
    context={"pipeline_version":"v3","experiment_id":config["experiment_id"],"method":method,"ablation":"stage4_final_nested_cv",
        "seed":int(config["outer_seed"]),"outer_fold":fold,"dataset_fold_identity":identity_hash,"split_hash":split,
        "cache_schema_version":int(config["cache_schema_version"]),"class_weight_mode":"explicit"}
    predictions=[]; started=time.perf_counter(); incremental_fits=0; failed=0; candidates=1; compute_seconds=0.; curve_extra=0
    if method=="baseline":
        chosen=Chromosome(**fixed); threshold=.5; checkpoint_path="snapshot_only_fixed_reference"
    else:
        threshold_cfg={**config["threshold"],"curve_persistence":"winner"}; cache_cfg={**config["cache"],"persistence":"memory"}
        evaluator=V2FitnessEvaluator(Xtr,ytr,inner,config["model"],config["fitness"],split_seed,context,cache_cfg,"inner",threshold_cfg)
        identity=CheckpointIdentity(config["experiment_id"],method,"stage4_final_nested_cv",int(config["outer_seed"]),fold)
        budget=int(config["candidate_budget"])
        if method=="ga_v3":
            ga={**config["ga_mechanics"],"generations":int(config["max_generations"]),"unique_candidate_budget":budget}
            result=run_ga_v3_checkpointed(evaluator,config["search_space"],ga,split_seed,config["early_stopping"],config["adaptive_mutation"],config["duplicates"],store,identity,config_hash,split,locked,resume=True)
        else:
            result=run_random_v3_checkpointed(evaluator,config["search_space"],budget,split_seed+100000,store,identity,config_hash,split,locked,resume=True)
        history=result.evaluation_history; candidates=int(history.chromosome_id.nunique()); failed=int(history.status.eq("failed").sum())
        if candidates!=budget: raise RuntimeError(f"{method} outer {fold}: expected {budget} candidates, got {candidates}")
        chosen=result.best_result.chromosome; threshold=result.best_result.decision_threshold; before=evaluator.actual_model_fits
        evaluator.persist_selected_threshold_curve(chosen); curve_extra=int(evaluator.actual_model_fits-before)
        curve=pd.DataFrame(evaluator.threshold_curve_rows); curve_target=_path(output,fold,method,"threshold_curve.csv"); curve_target.parent.mkdir(parents=True,exist_ok=True); write_csv(curve,curve_target)
        incremental_fits=int(evaluator.actual_model_fits); compute_seconds=float(history.evaluation_seconds.sum()); checkpoint_path=str(result.checkpoint_path)
    outer=_outer(method,chosen,threshold,Xtr,ytr,Xte,yte,config["model"],split_seed,context,prediction_rows=predictions)
    pred_target=_path(output,fold,method,"predictions.csv"); pred_target.parent.mkdir(parents=True,exist_ok=True); write_csv(pd.DataFrame(predictions),pred_target)
    row={"config_hash":config_hash,"split_hash":split,"candidate_budget":int(config["candidate_budget"]) if method!="baseline" else 1,
        "realized_candidates":candidates,"logical_inner_fits":candidates*int(config["inner_folds"]) if method!="baseline" else 0,
        "execution_inner_fits":incremental_fits,"threshold_curve_extra_fits":curve_extra,"candidate_compute_seconds":compute_seconds,
        "method_wall_seconds":time.perf_counter()-started,"checkpoint_path":checkpoint_path,"failed_evaluations":failed,
        "runtime_scope":"private_cache_parallel_fold_candidate_compute_not_end_to_end_speed_claim",**{key:outer[key] for key in ["method","seed","outer_fold","chromosome_id","f2","pr_auc","recall","precision","balanced_accuracy","tn","fp","fn","tp","decision_threshold","n_features_to_model","fit_seconds","predict_seconds"]}}
    target.parent.mkdir(parents=True,exist_ok=True); write_json(row,target); return row


def _run_fold(config,output,store,data,fold,indices):
    train_idx,test_idx=indices; order=["baseline",*config["search_methods"]]
    if fold%2: order=["baseline",*reversed(config["search_methods"])]
    return [_run_method(config,output,store,data,train_idx,test_idx,fold,method) for method in order]


def _summary(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.groupby("method",as_index=False).agg(contexts=("outer_fold","nunique"),mean_f2=("f2","mean"),f2_std=("f2","std"),mean_pr_auc=("pr_auc","mean"),
        mean_recall=("recall","mean"),mean_precision=("precision","mean"),mean_fp=("fp","mean"),mean_fn=("fn","mean"),logical_inner_fits=("logical_inner_fits","sum"),
        execution_inner_fits=("execution_inner_fits","sum"),candidate_compute_seconds=("candidate_compute_seconds","sum"),failed_evaluations=("failed_evaluations","sum"))


def select_final_winner(summary: pd.DataFrame) -> str:
    ranked=summary.sort_values(["mean_f2","mean_pr_auc","mean_precision","mean_fp","f2_std","method"],ascending=[False,False,False,True,True,True],kind="mergesort")
    return str(ranked.iloc[0].method)


def _report(output: Path, summary: pd.DataFrame, paired: pd.DataFrame, decision: dict[str,Any]) -> None:
    lines=["# V3 Stage 4 final nested-CV confirmation","","## Outcome","",f"All five outer folds completed. Final project winner: **{decision['winner']}**.",
        "This is a nested-CV project result, not external-dataset validation or a production claim.","","## Results","",
        "| Method | Mean F2 | F2 std | PR-AUC | Recall | Precision | FP | FN | Logical inner fits |","|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for x in summary.sort_values("method").itertuples(): lines.append(f"| {x.method} | {x.mean_f2:.4f} | {x.f2_std:.4f} | {x.mean_pr_auc:.4f} | {x.mean_recall:.4f} | {x.mean_precision:.4f} | {x.mean_fp:.1f} | {x.mean_fn:.1f} | {int(x.logical_inner_fits)} |")
    lines += ["","## Paired comparisons against Random Search","",paired.to_markdown(index=False),"","## Reproducibility and cost","",
        "The Stage 2 mechanics and Stage 3 budget decisions were hash-frozen before execution. Search states are checksummed after every chromosome; method/fold results are written as atomic snapshots.",
        "Five outer folds run in three lanes. Private caches prevent reuse across methods. Parallel end-to-end wall-clock is excluded from speed claims; exact logical fits and candidate-compute seconds are retained.","",
        "## Interpretation","",decision["interpretation"],""]
    (output/"STAGE4_FINAL_REPORT.md").write_text("\n".join(lines),encoding="utf-8")


def run_final_confirmation(config: dict[str,Any]) -> dict[str,Any]:
    output=ensure_output_dir(config["output_directory"]); write_json(_validate_freeze(config),output/"freeze_manifest.json")
    write_json(storage_preflight(output,config["cache"]),output/"storage_preflight.json")
    data=load_dataset(config["dataset_path"],config["target_column"],config["excluded_columns"])
    outer=make_outer_splits(data.y,"full",int(config["outer_seed"]),int(config["outer_folds"]),1.,True); store=CheckpointStore(config["checkpoint_directory"],"v3")
    rows=[]; target=len(outer)*(1+len(config["search_methods"])); write_json({"state":"running","completed_snapshots":0,"target_snapshots":target},output/"progress.json")
    try:
        workers=max(1,min(int(config.get("max_workers",1)),len(outer)))
        with ThreadPoolExecutor(max_workers=workers,thread_name_prefix="stage4-fold") as pool:
            futures={pool.submit(_run_fold,config,output,store,data,fold,indices):fold for fold,indices in enumerate(outer)}
            for future in as_completed(futures):
                rows.extend(future.result()); write_csv(pd.DataFrame(rows).sort_values(["outer_fold","method"]),output/"outer_results.csv")
                write_json({"state":"running","completed_snapshots":len(rows),"target_snapshots":target},output/"progress.json")
    except BaseException:
        write_json({"state":"interrupted","completed_snapshots":len(rows),"target_snapshots":target,"resume_command":f'python -m src.run_v3_final_confirmation --config "{config["_config_path"]}"'},output/"progress.json"); store.write_manifest(output/"checkpoint_manifest.csv"); raise
    frame=pd.DataFrame(rows).sort_values(["outer_fold","method"]).reset_index(drop=True); summary=_summary(frame); stats=statistical_summary(frame); paired=paired_comparisons(frame,"random_search")
    predictions=[]; curves=[]
    for fold in range(len(outer)):
        for method in ["baseline",*config["search_methods"]]:
            p=_path(output,fold,method,"predictions.csv");
            if p.exists(): predictions.append(pd.read_csv(p))
            c=_path(output,fold,method,"threshold_curve.csv")
            if c.exists(): curves.append(pd.read_csv(c))
    write_csv(frame,output/"outer_results.csv"); write_csv(summary,output/"comparison_summary.csv"); write_csv(stats,output/"statistical_summary.csv"); write_csv(paired,output/"paired_comparisons.csv")
    write_csv(pd.concat(predictions,ignore_index=True),output/"outer_predictions.csv"); write_csv(pd.concat(curves,ignore_index=True),output/"threshold_curves.csv")
    store.write_manifest(output/"checkpoint_manifest.csv"); write_json({key:value for key,value in config.items() if not key.startswith("_")},output/"experiment_config.json")
    pass_flag=bool(len(frame)==target and frame.failed_evaluations.eq(0).all() and frame.groupby("method").outer_fold.nunique().eq(len(outer)).all())
    winner=select_final_winner(summary); ga=summary[summary.method.eq("ga_v3")].iloc[0]; rs=summary[summary.method.eq("random_search")].iloc[0]
    ga_pair=paired[paired.method.eq("ga_v3")].iloc[0]
    interpretation=(f"GA mean F2 is {ga.mean_f2-rs.mean_f2:+.4f} versus matched Random Search and wins {int(ga_pair.wins)}/{int(ga_pair.pairs)} outer folds. "
        f"The paired bootstrap interval [{ga_pair.ci_low:+.4f}, {ga_pair.ci_high:+.4f}] includes zero, so this is a project-ranking result rather than a conclusive significance claim. "
        "Selection follows the frozen lexicographic rule: F2, PR-AUC, precision, fewer FP, then lower F2 variability.")
    decision={"experiment_id":config["experiment_id"],"state":"completed","stage4_pass":pass_flag,"winner":winner,"final_label":"final_project_nested_cv_winner",
        "contexts":len(outer),"failed_evaluations":int(frame.failed_evaluations.sum()),"candidate_budget":int(config["candidate_budget"]),"interpretation":interpretation,
        "ga_wins_vs_random":int(ga_pair.wins),"paired_contexts":int(ga_pair.pairs),"paired_f2_ci_low":float(ga_pair.ci_low),"paired_f2_ci_high":float(ga_pair.ci_high),
        "claim_scope":"nested_cv_same_dataset_not_external_validation","speed_claim":"candidate_compute_only_not_parallel_end_to_end_wall_clock"}
    write_json(decision,output/"decision.json"); _report(output,summary,paired,decision)
    write_json({"state":"completed","completed_snapshots":target,"target_snapshots":target,"completion_ratio":1.0},output/"progress.json"); return decision
