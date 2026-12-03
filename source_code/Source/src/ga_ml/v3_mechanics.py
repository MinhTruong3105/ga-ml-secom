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
from .v3_cache import SharedV3Cache
from .v3_checkpoint import CheckpointIdentity, CheckpointStore, sha256_json
from .v3_experiment import ablation_specs, storage_preflight
from .v3_search import run_ga_v3_checkpointed


def load_mechanics_config(path: str | Path) -> dict[str, Any]:
    source=Path(path).resolve(); config=json.loads(source.read_text(encoding="utf-8-sig")); root=source.parent.parent
    for key in ("dataset_path","output_directory"):
        value=Path(config[key]); config[key]=str(value if value.is_absolute() else (root/value).resolve())
    checkpoint=Path(config["checkpoint_directory"]); config["checkpoint_directory"]=str(checkpoint if checkpoint.is_absolute() else (root/checkpoint).resolve())
    config["_config_path"]=str(source)
    return config


def _rank(summary: pd.DataFrame) -> pd.DataFrame:
    ranked=summary.sort_values(
        ["mean_f2","mean_pr_auc","f2_std","mean_fp","variant"],
        ascending=[False,False,True,True,True],kind="mergesort",
    ).reset_index(drop=True)
    ranked["rank"]=np.arange(1,len(ranked)+1)
    return ranked


def _summarize(rows: pd.DataFrame, stage: str) -> pd.DataFrame:
    current=rows[rows.stage.eq(stage)].copy()
    summary=current.groupby("variant",as_index=False).agg(
        contexts=("seed","nunique"), mean_f2=("f2","mean"), f2_std=("f2","std"),
        mean_pr_auc=("pr_auc","mean"), mean_recall=("recall","mean"),
        mean_precision=("precision","mean"), mean_fp=("fp","mean"), mean_fn=("fn","mean"),
        mean_runtime_seconds=("incremental_runtime_seconds","mean"),
        incremental_model_fits=("incremental_model_fits","sum"),
        failed_evaluations=("failed_evaluations","sum"),
        realized_candidates=("realized_candidates","min"),
    )
    summary["f2_std"]=summary.f2_std.fillna(0.0); summary.insert(0,"stage",stage)
    return _rank(summary)


def _job(config: dict[str,Any], data, variant: dict[str,Any], seed: int, stage: dict[str,Any], shared_cache: SharedV3Cache):
    output=Path(config["output_directory"]); outer=make_outer_splits(data.y,"development",seed,1,float(config["development_test_size"]),True)[0]
    train_idx,test_idx=outer; Xtr=data.X.iloc[train_idx].reset_index(drop=True); ytr=data.y.iloc[train_idx].reset_index(drop=True); Xte=data.X.iloc[test_idx].reset_index(drop=True); yte=data.y.iloc[test_idx].reset_index(drop=True)
    inner=make_inner_splits(ytr,int(config["inner_folds"]),seed,True); split=split_hash(inner)
    identity_hash=stable_hash({"dataset":config["dataset_path"],"seed":seed,"train":train_idx.tolist()})[:24]
    context={"pipeline_version":"v3","experiment_id":config["experiment_id"],"stage":stage["name"],"variant":variant["id"],"seed":seed,"outer_fold":0,"dataset_fold_identity":identity_hash,"split_hash":split,"cache_schema_version":int(config["cache_schema_version"]),"class_weight_mode":"explicit"}
    cache_config={**config["cache"],"persistence":"memory"}
    evaluator=shared_cache.attach(
        V2FitnessEvaluator(Xtr,ytr,inner,config["model"],config["fitness"],seed,context,cache_config,"inner",{**config["threshold"],"curve_persistence":"none"})
    )
    specs,fixed=ablation_specs(); locked={key:value for key,value in fixed.items() if key not in specs["G5"]["free"]}
    ga={
        "population_size":int(variant["population_size"]), "generations":int(config["max_generations"]),
        "unique_candidate_budget":int(stage["budget"]), "crossover_rate":float(variant["crossover_rate"]),
        "mutation_rate":float(variant["mutation_rate"]), "elite_size":int(variant["elite_size"]),
        "tournament_size":int(variant["tournament_size"]),
    }
    adaptive={**config["adaptive_mutation"],"enabled":bool(variant["adaptive_mutation"])}
    duplicates={**config["duplicates"],"enabled":bool(variant["duplicate_control"])}
    stable_contract={"variant":variant,"max_generations":config["max_generations"],"space":config["search_space"],"model":config["model"],"fitness":config["fitness"],"threshold":config["threshold"],"locked":locked,"inner_folds":config["inner_folds"]}
    store=CheckpointStore(config["checkpoint_directory"],"v3"); identity=CheckpointIdentity(config["experiment_id"],"ga_mechanics",variant["id"],seed,0)
    started=time.perf_counter()
    result=run_ga_v3_checkpointed(evaluator,config["search_space"],ga,seed,config["early_stopping"],adaptive,duplicates,store,identity,sha256_json(stable_contract),split,locked,resume=True,allow_budget_extension=True)
    elapsed=time.perf_counter()-started; chosen=result.best_result
    outer_row=_outer(variant["id"],chosen.chromosome,chosen.decision_threshold,Xtr,ytr,Xte,yte,config["model"],seed,context)
    history=result.evaluation_history; failed=int(history.status.eq("failed").sum())
    row={**context,"candidate_budget":int(stage["budget"]),"realized_candidates":int(history.chromosome_id.nunique()),"evaluated_new":int(result.evaluated_new),"incremental_model_fits":int(evaluator.actual_model_fits),"incremental_runtime_seconds":elapsed,"resumed":bool(result.resumed),"stop_reason":result.stop_reason,"best_generation":int(result.best_generation),"failed_evaluations":failed,**{key:outer_row[key] for key in ["f2","pr_auc","recall","precision","balanced_accuracy","fp","fn","n_features_to_model"]}}
    history=history.assign(stage_snapshot=stage["name"],variant=variant["id"],seed=seed)
    generations=result.generation_history.assign(stage_snapshot=stage["name"],variant=variant["id"],seed=seed)
    return row,history,generations


def _seed_batch(config, data, selected, variants, seed, stage, shared_cache):
    return [_job(config,data,variants[name],int(seed),stage,shared_cache) for name in selected]


def run_mechanics_screening(config: dict[str,Any]) -> dict[str,Any]:
    output=ensure_output_dir(config["output_directory"]); preflight=storage_preflight(output,config["cache"]); write_json(preflight,output/"storage_preflight.json")
    data=load_dataset(config["dataset_path"],config["target_column"],config["excluded_columns"])
    variants={item["id"]:item for item in config["variants"]}; selected=list(variants); rows=[]; summaries=[]; decisions=[]; latest_history={}; latest_generations={}
    seed_caches={int(seed):SharedV3Cache(output/"cache"/f"seed-{int(seed)}-shared","memory",float(config["cache"]["max_memory_mb"])) for seed in config["seeds"]}
    for stage_index,stage in enumerate(config["stages"]):
        with ThreadPoolExecutor(max_workers=min(int(config.get("max_workers",1)),len(config["seeds"])),thread_name_prefix="ga-mechanics") as pool:
            futures={pool.submit(_seed_batch,config,data,selected,variants,int(seed),stage,seed_caches[int(seed)]):int(seed) for seed in config["seeds"]}
            for future in as_completed(futures):
                for row,history,generations in future.result():
                    rows.append(row); key=(row["variant"],int(row["seed"])); latest_history[key]=history; latest_generations[key]=generations
                    write_csv(pd.DataFrame(rows),output/"stage_results.csv")
        frame=pd.DataFrame(rows); summary=_summarize(frame,stage["name"]); summaries.append(summary)
        keep=int(stage.get("keep",len(summary))); promoted=summary.head(keep).variant.tolist()
        decision={"stage":stage["name"],"candidate_budget":int(stage["budget"]),"evaluated_variants":selected,"promoted_variants":promoted,"ranking":summary.to_dict(orient="records"),"rule":"mean_f2, mean_pr_auc, lower_f2_std, fewer_fp","runtime_scope":"cache_assisted_screening_not_valid_for_speed_claims"}
        decisions.append(decision); write_csv(pd.concat(summaries,ignore_index=True),output/"stage_summary.csv"); write_json({"experiment_id":config["experiment_id"],"decisions":decisions,"state":"running"},output/"promotion_decisions.json")
        selected=promoted
    evaluations=pd.concat(latest_history.values(),ignore_index=True) if latest_history else pd.DataFrame(); generations=pd.concat(latest_generations.values(),ignore_index=True) if latest_generations else pd.DataFrame()
    write_csv(evaluations,output/"evaluation_history.csv"); write_csv(generations,output/"generation_history.csv")
    total_failed=int(pd.DataFrame(rows).failed_evaluations.sum()); final_summary=summaries[-1]; winner=final_summary.iloc[0].variant
    payload={"experiment_id":config["experiment_id"],"state":"completed","winner":winner,"finalists":final_summary.variant.tolist(),"failed_evaluations":total_failed,"decisions":decisions,"stage2_pass":bool(total_failed==0 and all(item.contexts.eq(len(config["seeds"])).all() for item in summaries))}
    write_json(payload,output/"promotion_decisions.json"); write_json({key:value for key,value in config.items() if not key.startswith("_")},output/"experiment_config.json")
    return payload
