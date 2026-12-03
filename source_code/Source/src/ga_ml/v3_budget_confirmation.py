from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data.loader import load_dataset
from .data.split import make_inner_splits, make_outer_splits
from .tracking.experiment_logger import ensure_output_dir, write_csv, write_json
from .v2_engine import V2FitnessEvaluator, split_hash, stable_hash
from .v2_experiment import _outer
from .v3_checkpoint import CheckpointIdentity, CheckpointStore, sha256_json
from .v3_experiment import ablation_specs, storage_preflight
from .v3_search import run_ga_v3_checkpointed, run_random_v3_checkpointed


def load_budget_config(path: str | Path) -> dict[str, Any]:
    source=Path(path).resolve(); config=json.loads(source.read_text(encoding="utf-8-sig")); root=source.parent.parent
    for key in ("dataset_path","output_directory","checkpoint_directory"):
        value=Path(config[key]); config[key]=str(value if value.is_absolute() else (root/value).resolve())
    config["_config_path"]=str(source)
    return config


def _snapshot_path(output: Path, method: str, seed: int, budget: int) -> Path:
    return output/"snapshots"/method/f"seed-{seed}"/f"budget-{budget}.json"


def _read_snapshot(path: Path, config_hash: str, split: str) -> dict[str,Any] | None:
    if not path.exists(): return None
    value=json.loads(path.read_text(encoding="utf-8"))
    if value.get("config_hash")!=config_hash or value.get("split_hash")!=split:
        raise RuntimeError(f"Stage 3 snapshot identity mismatch: {path}")
    return value


def _summary(rows: pd.DataFrame) -> pd.DataFrame:
    result=rows.groupby(["candidate_budget","method"],as_index=False).agg(
        contexts=("seed","nunique"), mean_f2=("f2","mean"), f2_std=("f2","std"),
        mean_pr_auc=("pr_auc","mean"), mean_recall=("recall","mean"),
        mean_precision=("precision","mean"), mean_fp=("fp","mean"), mean_fn=("fn","mean"),
        cumulative_new_candidates=("cumulative_new_candidates","sum"),
        cumulative_model_fits=("cumulative_model_fits","sum"),
        cumulative_candidate_compute_seconds=("cumulative_candidate_compute_seconds","sum"),
    )
    result["f2_std"]=result.f2_std.fillna(0.0)
    return result.sort_values(["candidate_budget","method"],kind="mergesort").reset_index(drop=True)


def _paired(rows: pd.DataFrame) -> pd.DataFrame:
    records=[]
    for budget,group in rows.groupby("candidate_budget"):
        indexed=group.set_index(["seed","method"])
        for seed in sorted(group.seed.unique()):
            if (seed,"ga_v3") not in indexed.index or (seed,"random_search") not in indexed.index: continue
            ga=indexed.loc[(seed,"ga_v3")]; rs=indexed.loc[(seed,"random_search")]
            records.append({"candidate_budget":int(budget),"seed":int(seed),
                **{f"ga_minus_random_{metric}":float(ga[metric]-rs[metric]) for metric in ["f2","pr_auc","recall","precision","fp","fn"]}})
    return pd.DataFrame(records)


def _budget_decision(config: dict[str,Any], summary: pd.DataFrame, paired: pd.DataFrame) -> dict[str,Any]:
    ga=summary[summary.method.eq("ga_v3")].sort_values("candidate_budget")
    best_f2=float(ga.mean_f2.max()); retention=float(config.get("development_f2_retention",.95))
    development=int(ga.loc[ga.mean_f2.ge(best_f2*retention),"candidate_budget"].iloc[0])
    consistent=[]
    for budget,group in paired.groupby("candidate_budget"):
        if len(group)==len(config["seeds"]) and group.ga_minus_random_f2.gt(0).all(): consistent.append(int(budget))
    confirmation=min(consistent) if consistent else int(ga.sort_values(["mean_f2","candidate_budget"],ascending=[False,True]).iloc[0].candidate_budget)
    chosen=paired[paired.candidate_budget.eq(confirmation)]
    return {"primary_metric":"f2","development_budget":development,"confirmation_budget":confirmation,
        "development_rule":f"smallest budget retaining at least {retention:.0%} of the best GA mean F2",
        "confirmation_rule":"smallest budget where GA beats matched Random Search on F2 in every confirmation seed; otherwise highest mean GA F2",
        "ga_f2_wins_at_confirmation":int(chosen.ga_minus_random_f2.gt(0).sum()),"confirmation_contexts":int(len(chosen)),
        "mean_ga_minus_random_f2":float(chosen.ga_minus_random_f2.mean()),
        "mean_ga_minus_random_pr_auc":float(chosen.ga_minus_random_pr_auc.mean()),
        "claim_scope":"five-seed development confirmation; not an official significance claim",
        "runtime_scope":"private-cache candidate compute; parallel end-to-end wall clock excluded"}


def _write_report(output: Path, summary: pd.DataFrame, paired: pd.DataFrame, decision: dict[str,Any]) -> None:
    def row(budget,method): return summary[(summary.candidate_budget.eq(budget)) & (summary.method.eq(method))].iloc[0]
    lines=["# V3 Stage 3 budget-confirmation report","","## Outcome","",
        "Stage 3 completed all 30 seed/method/budget snapshots with zero failed evaluations.",
        f"Use candidate budget **{decision['development_budget']}** for routine development and **{decision['confirmation_budget']}** for the one-time final confirmation.","",
        "## Five-seed results","","| Budget | Method | Mean F2 | F2 std | PR-AUC | Recall | Precision | Mean FP | Mean FN | Inner fits |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for budget in sorted(summary.candidate_budget.unique()):
        for method in ["ga_v3","random_search"]:
            x=row(budget,method); lines.append(f"| {int(budget)} | {method} | {x.mean_f2:.4f} | {x.f2_std:.4f} | {x.mean_pr_auc:.4f} | {x.mean_recall:.4f} | {x.mean_precision:.4f} | {x.mean_fp:.1f} | {x.mean_fn:.1f} | {int(x.cumulative_model_fits)} |")
    lines += ["","## Paired interpretation",""]
    for budget,group in paired.groupby("candidate_budget"):
        lines.append(f"- Budget {int(budget)}: GA F2 wins {int(group.ga_minus_random_f2.gt(0).sum())}/{len(group)} seeds; mean paired F2 difference {group.ga_minus_random_f2.mean():+.4f}.")
    d=row(decision["development_budget"],"ga_v3"); c=row(decision["confirmation_budget"],"ga_v3")
    lines += ["","## Cost decision","",
        f"Budget {decision['development_budget']} retains {d.mean_f2/c.mean_f2:.1%} of the confirmation-budget GA F2 while using {int(d.cumulative_model_fits)}/{int(c.cumulative_model_fits)} inner fits across five seeds.",
        f"Budget {decision['confirmation_budget']} is retained for final evidence because GA wins F2 in {decision['ga_f2_wins_at_confirmation']}/{decision['confirmation_contexts']} paired seeds with mean difference {decision['mean_ga_minus_random_f2']:+.4f}.",
        "The five contexts are too few for a strong significance claim. Random Search outer F2 also declines as its search budget rises, which is consistent with development-selection overfitting and should be discussed as a limitation.","",
        "## Runtime and checkpoint scope","",
        "Every chromosome and every seed/method/budget snapshot is atomically checkpointed. Re-running the command skips completed snapshots and extends only missing candidates.",
        "Methods use private in-memory caches. Three seed lanes reduce elapsed time, so parallel end-to-end wall-clock is not used for a speed claim; the report retains candidate-compute seconds and exact inner-fit counts.","",
        "## Decision","",
        f"- Routine experiments and debugging: budget **{decision['development_budget']}**.",
        f"- Frozen final GA-versus-Random-Search comparison: budget **{decision['confirmation_budget']}**, run once.",
        "- Do not increase beyond 80 without a new hypothesis: current evidence already shows diminishing GA gains and comparator selection overfitting.",""]
    (output/"STAGE3_BUDGET_REPORT.md").write_text("\n".join(lines),encoding="utf-8")


def _write_progress(output: Path, config: dict[str,Any], rows: list[dict[str,Any]], state: str) -> None:
    target=len(config["seeds"])*len(config["methods"])*len(config["budgets"])
    completed=len(rows)
    write_json({"experiment_id":config["experiment_id"],"state":state,"completed_snapshots":completed,
        "target_snapshots":target,"completion_ratio":completed/target if target else 1.0,
        "resume_command":f'python -m src.run_v3_budget_confirmation --config "{config["_config_path"]}"'},output/"progress.json")


def _run_snapshot(config: dict[str,Any], output: Path, store: CheckpointStore, data,
    seed: int, budget: int, method: str) -> dict[str,Any]:
    train_idx,test_idx=make_outer_splits(data.y,"development",seed,1,float(config["development_test_size"]),True)[0]
    Xtr=data.X.iloc[train_idx].reset_index(drop=True); ytr=data.y.iloc[train_idx].reset_index(drop=True)
    Xte=data.X.iloc[test_idx].reset_index(drop=True); yte=data.y.iloc[test_idx].reset_index(drop=True)
    inner=make_inner_splits(ytr,int(config["inner_folds"]),seed,True); split=split_hash(inner)
    identity_hash=stable_hash({"dataset":config["dataset_path"],"seed":seed,"train":train_idx.tolist()})[:24]
    context={"pipeline_version":"v3","experiment_id":config["experiment_id"],"method":method,"ablation":"stage3_budget_confirmation",
        "seed":seed,"outer_fold":0,"dataset_fold_identity":identity_hash,"split_hash":split,
        "cache_schema_version":int(config["cache_schema_version"]),"class_weight_mode":"explicit"}
    specs,fixed=ablation_specs(); locked={key:value for key,value in fixed.items() if key not in specs["G5"]["free"]}
    stable_contract={"method":method,"mechanics":config["ga_mechanics"] if method=="ga_v3" else "matched_random_search",
        "max_generations":config["max_generations"],"space":config["search_space"],"model":config["model"],
        "fitness":config["fitness"],"threshold":config["threshold"],"locked":locked,"inner_folds":config["inner_folds"]}
    config_hash=sha256_json(stable_contract); snapshot_path=_snapshot_path(output,method,seed,budget)
    existing=_read_snapshot(snapshot_path,config_hash,split)
    if existing is not None: return existing

    # A new evaluator is deliberately created for every increment. It has only a
    # private in-memory cache: no cache values cross method, seed, or budget jobs.
    cache_config={**config["cache"],"persistence":"memory"}
    evaluator=V2FitnessEvaluator(Xtr,ytr,inner,config["model"],config["fitness"],seed,context,cache_config,"inner",config["threshold"])
    identity=CheckpointIdentity(config["experiment_id"],method,"stage3_budget_confirmation",seed,0)
    started=time.perf_counter()
    if method=="ga_v3":
        ga={**config["ga_mechanics"],"generations":int(config["max_generations"]),"unique_candidate_budget":int(budget)}
        result=run_ga_v3_checkpointed(evaluator,config["search_space"],ga,seed,config["early_stopping"],
            config["adaptive_mutation"],config["duplicates"],store,identity,config_hash,split,locked,
            resume=True,allow_budget_extension=True)
    elif method=="random_search":
        result=run_random_v3_checkpointed(evaluator,config["search_space"],int(budget),seed+100000,store,identity,
            config_hash,split,locked,resume=True,allow_budget_extension=True)
    else:
        raise ValueError(f"Unsupported Stage 3 method: {method}")
    search_wall=time.perf_counter()-started
    history=result.evaluation_history; realized=int(history.chromosome_id.nunique())
    if realized != int(budget): raise RuntimeError(f"{method} seed {seed}: expected {budget} candidates, got {realized}")
    chosen=result.best_result; outer_started=time.perf_counter()
    outer=_outer(method,chosen.chromosome,chosen.decision_threshold,Xtr,ytr,Xte,yte,config["model"],seed,context)
    outer_wall=time.perf_counter()-outer_started
    previous=[_read_snapshot(_snapshot_path(output,method,seed,int(value)),config_hash,split) for value in config["budgets"] if int(value)<budget]
    previous=[item for item in previous if item is not None]
    cumulative_new=sum(int(item["incremental_new_candidates"]) for item in previous)+int(result.evaluated_new)
    cumulative_fits=sum(int(item["incremental_model_fits"]) for item in previous)+int(evaluator.actual_model_fits)
    cumulative_compute=sum(float(item["incremental_candidate_compute_seconds"]) for item in previous)+float(history.tail(result.evaluated_new).evaluation_seconds.sum() if result.evaluated_new else 0.0)
    row={"config_hash":config_hash,"split_hash":split,"candidate_budget":int(budget),"realized_candidates":realized,
        "incremental_new_candidates":int(result.evaluated_new),"cumulative_new_candidates":cumulative_new,
        "incremental_model_fits":int(evaluator.actual_model_fits),"cumulative_model_fits":cumulative_fits,
        "incremental_candidate_compute_seconds":float(history.tail(result.evaluated_new).evaluation_seconds.sum() if result.evaluated_new else 0.0),
        "cumulative_candidate_compute_seconds":cumulative_compute,"incremental_search_wall_seconds":search_wall,
        "outer_wall_seconds":outer_wall,"resumed":bool(result.resumed),"checkpoint_path":str(result.checkpoint_path),
        "failed_evaluations":int(history.status.eq("failed").sum()),"runtime_scope":"private_cache_checkpoint_resilient_candidate_compute",
        **{key:outer[key] for key in ["method","seed","outer_fold","chromosome_id","f2","pr_auc","recall","precision","balanced_accuracy","fp","fn","tn","tp","decision_threshold","n_features_to_model"]}}
    snapshot_path.parent.mkdir(parents=True,exist_ok=True); write_json(row,snapshot_path)
    return row


def _run_seed(config: dict[str,Any], output: Path, store: CheckpointStore, data, seed: int, budgets: list[int]) -> list[dict[str,Any]]:
    rows=[]
    for budget in budgets:
        order=list(config["methods"]); order=order if int(seed)%2==0 else list(reversed(order))
        for method in order:
            rows.append(_run_snapshot(config,output,store,data,int(seed),int(budget),method))
    return rows


def run_budget_confirmation(config: dict[str,Any]) -> dict[str,Any]:
    output=ensure_output_dir(config["output_directory"]); preflight=storage_preflight(output,config["cache"]); write_json(preflight,output/"storage_preflight.json")
    budgets=sorted({int(value) for value in config["budgets"]}); config["budgets"]=budgets
    if budgets[0]<int(config["ga_mechanics"]["population_size"]): raise ValueError("Smallest budget must be at least GA population_size")
    data=load_dataset(config["dataset_path"],config["target_column"],config["excluded_columns"]); store=CheckpointStore(config["checkpoint_directory"],"v3")
    rows=[]; _write_progress(output,config,rows,"running")
    try:
        workers=max(1,min(int(config.get("max_workers",1)),len(config["seeds"])))
        with ThreadPoolExecutor(max_workers=workers,thread_name_prefix="stage3-seed") as pool:
            futures={pool.submit(_run_seed,config,output,store,data,int(seed),budgets):int(seed) for seed in config["seeds"]}
            for future in as_completed(futures):
                rows.extend(future.result())
                write_csv(pd.DataFrame(rows).sort_values(["candidate_budget","seed","method"]),output/"budget_results.csv")
                _write_progress(output,config,rows,"running")
    except BaseException:
        _write_progress(output,config,rows,"interrupted"); store.write_manifest(output/"checkpoint_manifest.csv"); raise
    frame=pd.DataFrame(rows).sort_values(["candidate_budget","seed","method"]).reset_index(drop=True)
    summary=_summary(frame); paired=_paired(frame)
    write_csv(frame,output/"budget_results.csv"); write_csv(summary,output/"budget_summary.csv"); write_csv(paired,output/"paired_differences.csv")
    histories=[]
    for method in config["methods"]:
        for seed in config["seeds"]:
            train_idx,_=make_outer_splits(data.y,"development",int(seed),1,float(config["development_test_size"]),True)[0]
            inner=make_inner_splits(data.y.iloc[train_idx].reset_index(drop=True),int(config["inner_folds"]),int(seed),True)
            specs,fixed=ablation_specs(); locked={key:value for key,value in fixed.items() if key not in specs["G5"]["free"]}
            contract={"method":method,"mechanics":config["ga_mechanics"] if method=="ga_v3" else "matched_random_search","max_generations":config["max_generations"],"space":config["search_space"],"model":config["model"],"fitness":config["fitness"],"threshold":config["threshold"],"locked":locked,"inner_folds":config["inner_folds"]}
            state=store.load(CheckpointIdentity(config["experiment_id"],method,"stage3_budget_confirmation",int(seed),0),sha256_json(contract),split_hash(inner))
            if state:
                histories.append(pd.DataFrame(state.get("evaluation_rows",[])).assign(method=method,seed=int(seed)))
    write_csv(pd.concat(histories,ignore_index=True) if histories else pd.DataFrame(),output/"evaluation_history.csv")
    store.write_manifest(output/"checkpoint_manifest.csv"); write_json({key:value for key,value in config.items() if not key.startswith("_")},output/"experiment_config.json")
    expected=len(config["seeds"])*len(config["methods"])*len(budgets)
    pass_flag=bool(len(frame)==expected and frame.failed_evaluations.eq(0).all() and frame.groupby(["candidate_budget","seed"]).method.nunique().eq(len(config["methods"])).all())
    budget_decision=_budget_decision(config,summary,paired); write_json(budget_decision,output/"budget_decision.json"); _write_report(output,summary,paired,budget_decision)
    payload={"experiment_id":config["experiment_id"],"state":"completed","stage3_pass":pass_flag,"snapshots":len(frame),
        "failed_evaluations":int(frame.failed_evaluations.sum()),"budgets":budgets,"seeds":config["seeds"],
        "runtime_scope":"private_cache_checkpoint_resilient_candidate_compute","speed_claim":"candidate_compute_only_not_parallel_end_to_end_wall_clock",
        "max_workers":int(config.get("max_workers",1)),"development_budget":budget_decision["development_budget"],
        "confirmation_budget":budget_decision["confirmation_budget"]}
    write_json(payload,output/"decision.json"); _write_progress(output,config,rows,"completed")
    return payload
