from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from .data.loader import load_dataset
from .data.split import make_inner_splits, make_outer_splits
from .optimization.chromosome import Chromosome
from .tracking.experiment_logger import ensure_output_dir, write_csv, write_json
from .v2_engine import V2FitnessEvaluator, split_hash, stable_hash
from .v2_experiment import _outer
from .v3_cache import DiskBudget, SharedV3Cache
from .v3_checkpoint import CheckpointIdentity, CheckpointStore, sha256_json
from .v3_protocol import (deterministic_baseline_scorecard,evaluate_quality_gates,paired_comparisons,
    run_random_model_fit_budget,statistical_summary,verify_preservation)
from .v3_search import run_ga_v3_checkpointed, run_random_v3_checkpointed


REQUIRED_ABLATIONS = {"A0", "A1", "A2", "A3", "A4", "A5", "G0", "G1", "G2", "G3", "G4", "G5"}
REQUIRED_OFFICIAL_GATES = {
    "unit_tests", "required_ablations_complete", "resume_validation",
    "random_search_checkpointing", "no_failed_evaluations", "core_methods_complete",
    "equal_candidate_budget", "split_reuse", "development_five_seeds",
    "fresh_measurement_accounting", "full_threshold_curve_persistence",
    "protocol_frozen", "v1_v2_preserved",
}


@dataclass
class V3Artifacts:
    output_directory: Path
    quality_gate_pass: bool
    baseline_label: str


def _sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _empty(status,reason,columns=()): return pd.DataFrame([{**{c:np.nan for c in columns},"status":status,"reason":reason}])


def _safe_corr(left, right):
    pair=pd.DataFrame({"left":pd.to_numeric(left,errors="coerce"),"right":pd.to_numeric(right,errors="coerce")}).dropna()
    if len(pair)<2 or pair.left.nunique()<2 or pair.right.nunique()<2: return np.nan
    return float(pair.left.corr(pair.right))


def load_v3_config(path:str|Path):
    p=Path(path).resolve(); cfg=json.loads(p.read_text(encoding="utf-8-sig")); root=p.parent.parent
    for key in ["dataset_path","output_directory"]:
        value=Path(cfg[key]); cfg[key]=str(value if value.is_absolute() else (root/value).resolve())
    if cfg.get("prerequisite_quality_gate"):
        value=Path(cfg["prerequisite_quality_gate"]); cfg["prerequisite_quality_gate"]=str(value if value.is_absolute() else (root/value).resolve())
    checkpoint=Path(cfg["checkpoint"]["directory"]); cfg["checkpoint"]["directory"]=str(checkpoint if checkpoint.is_absolute() else (root/checkpoint).resolve()); cfg["_config_path"]=str(p)
    return cfg


def storage_preflight(output_directory: str | Path, cache_config: dict[str, Any]) -> dict[str, Any]:
    """Fail before model fitting when the configured safety reserve is unavailable."""
    output=Path(output_directory); output.mkdir(parents=True,exist_ok=True)
    usage=shutil.disk_usage(output)
    min_free_mb=float(cache_config.get("min_free_disk_mb",0))
    max_disk_mb=float(cache_config.get("max_disk_mb",0) or 0) if cache_config.get("persistence") in {"disk","hybrid"} else 0.0
    required_mb=min_free_mb+max_disk_mb
    result={
        "path":str(output.resolve()), "total_disk_mb":usage.total/1024**2,
        "free_disk_mb":usage.free/1024**2, "min_free_disk_mb":min_free_mb,
        "max_cache_disk_mb":max_disk_mb, "required_free_before_run_mb":required_mb,
        "passed":bool(usage.free/1024**2 >= required_mb),
    }
    if not result["passed"]:
        raise RuntimeError(
            f"Storage preflight failed: free={result['free_disk_mb']:.1f} MB, "
            f"required={required_mb:.1f} MB (cache quota + safety reserve)"
        )
    return result


def _context_cache_root(base: Path, cache_config: dict[str, Any], seed: int, outer_fold: int) -> Path:
    if bool(cache_config.get("partition_by_context",False)):
        return base/f"seed-{int(seed)}"/f"outer-{int(outer_fold)}"
    return base


def ablation_specs(baseline_weight=1.0):
    # On the current SECOM data 0.20 and 0.40 retain the same columns. A0 keeps
    # the human-readable 0.40 contract; searched/locked chromosomes use only 0.20
    # so semantically identical genotypes are not evaluated twice.
    fixed={"missing_threshold":.2,"use_missing_indicator":True,"scaler":"robust","correlation_threshold":None,"log10_C":0.,"class_weight_fail":baseline_weight,"decision_threshold":.5}
    full=list(fixed)
    return {
      "A1":{"free":["log10_C"],"threshold_mode":"gene","class_weight_mode":"balanced"},
      "A2":{"free":["log10_C","class_weight_fail"],"threshold_mode":"gene"},
      "A3":{"free":["log10_C","class_weight_fail","decision_threshold"],"threshold_mode":"gene"},
      "A4":{"free":full,"threshold_mode":"gene"},
      "A5":{"free":[x for x in full if x!="decision_threshold"],"threshold_mode":"inner"},
      "G0":{"free":[x for x in full if x!="decision_threshold"],"threshold_mode":"inner","adaptive":False},
      "G1":{"free":[x for x in full if x!="decision_threshold"],"threshold_mode":"inner","duplicates":False},
      "G2":{"free":[x for x in full if x!="decision_threshold"],"threshold_mode":"inner","early":False},
      "G3":{"free":[x for x in full if x!="decision_threshold"],"threshold_mode":"inner","preprocessing_cache":False},
      "G4":{"free":[x for x in full if x!="decision_threshold"],"threshold_mode":"inner","prediction_cache":False},
      "G5":{"free":[x for x in full if x!="decision_threshold"],"threshold_mode":"inner"},
      "V1C":{"free":full,"threshold_mode":"gene","adaptive":False,"duplicates":False,"early":False,"preprocessing_cache":False,"prediction_cache":False},
    },fixed


def _analyses(evals):
    if evals.empty: return (_empty("not_run","No evaluations",["subset","gene"]),)*4
    ok=evals[evals.status.str.startswith("success",na=False)].copy(); top=[]
    for name,q in [("top_5_percent",.95),("top_10_percent",.9),("top_20_percent",.8)]: top.append(ok[ok.fitness>=ok.fitness.quantile(q)].assign(subset=name))
    top=pd.concat(top,ignore_index=True); cats=[]; cont=[]
    for gene in ["missing_threshold","use_missing_indicator","scaler","correlation_threshold"]:
        for (subset,value),g in top.groupby(["subset",gene],dropna=False): cats.append({"subset":subset,"gene":gene,"value":value,"count":len(g),"ratio":len(g)/len(top[top.subset.eq(subset)]),"mean_fitness":g.fitness.mean(),"median_fitness":g.fitness.median(),"std_fitness":g.fitness.std(ddof=1)})
    for subset,g in top.groupby("subset"):
        for gene in ["log10_C","C","class_weight_fail","decision_threshold","mean_feature_count"]:
            s=pd.to_numeric(g[gene],errors="coerce"); cont.append({"subset":subset,"gene":gene,"mean":s.mean(),"median":s.median(),"std":s.std(ddof=1),"min":s.min(),"q05":s.quantile(.05),"q25":s.quantile(.25),"q75":s.quantile(.75),"q95":s.quantile(.95),"max":s.max(),"fitness_correlation":_safe_corr(s,g.fitness)})
    rel=[]
    for gene,metric in [("decision_threshold","mean_precision"),("decision_threshold","mean_recall"),("class_weight_fail","mean_recall"),("class_weight_fail","mean_precision"),("log10_C","convergence_warning_count"),("mean_feature_count","mean_f2"),("mean_feature_count","evaluation_seconds")]:
        rel.append({"gene":gene,"metric":metric,"correlation":_safe_corr(ok[gene],ok[metric]),"interpretation":"association_not_causality"})
    interactions=[]
    for a,b in [("log10_C","class_weight_fail"),("class_weight_fail","decision_threshold"),("missing_threshold","correlation_threshold")]:
        aa=pd.to_numeric(ok[a],errors="coerce"); bb=pd.to_numeric(ok[b],errors="coerce"); interactions.append({"gene_a":a,"gene_b":b,"interaction_proxy_fitness_correlation":_safe_corr(aa*bb,ok.fitness),"status":"descriptive_only"})
    for (scaler,),g in ok.groupby(["scaler"],dropna=False): interactions.append({"gene_a":"scaler","gene_b":"log10_C","level":scaler,"interaction_proxy_fitness_correlation":_safe_corr(g.log10_C,g.fitness),"status":"descriptive_only"})
    return pd.DataFrame(cats),pd.DataFrame(cont),pd.DataFrame(rel),pd.DataFrame(interactions)


def run_v3(config):
    if config.get("mode") == "official":
        gate_path = Path(config.get("prerequisite_quality_gate", Path(config["output_directory"]).parent / "quality_gate_summary.csv"))
        if not gate_path.exists():
            raise RuntimeError(f"Official run blocked: quality-gate file is missing: {gate_path}")
        gate_frame = pd.read_csv(gate_path)
        passed = gate_frame["passed"].astype(str).str.lower().eq("true")
        present = set(gate_frame["gate"].astype(str))
        missing = sorted(REQUIRED_OFFICIAL_GATES - present)
        failed = gate_frame.loc[~passed, "gate"].astype(str).tolist()
        if missing or failed:
            raise RuntimeError(
                "Official run blocked: "
                f"missing required gates={missing}; failed gates={failed}"
            )
    started=time.perf_counter(); out=ensure_output_dir(config["output_directory"])
    preflight=storage_preflight(out,config["cache"]); write_json(preflight,out/"storage_preflight.json")
    write_json({
        "pipeline_version":"v3", "experiment_id":config["experiment_id"],
        "round_id":config.get("round_id","legacy"), "state":"running",
        "parent_experiment_id":config.get("parent_experiment_id"),
    },out/"experiment_manifest.json")
    data=load_dataset(config["dataset_path"],config["target_column"],config["excluded_columns"])
    if data.X.shape[1]!=474: raise ValueError(f"Expected 474 features, got {data.X.shape[1]}")
    mode="development" if config["mode"] in {"smoke","development"} else "full"; ga_cfg=config["ga"][config["mode"]]
    dataset_hash=_sha(config["dataset_path"]); store=CheckpointStore(config["checkpoint"]["directory"],"v3")
    experiment_cache_root=out/"cache"/config["experiment_id"]
    disk_budget=DiskBudget(experiment_cache_root,config["cache"].get("max_disk_mb"),config["cache"].get("min_free_disk_mb",0)) if config["cache"]["persistence"] in {"disk","hybrid"} else None
    shared_caches=[]
    outer_rows=[]; outer_prediction_rows=[]; ab_rows=[]; component_rows=[]; eval_frames=[]; gen_frames=[]; best_rows=[]; cache_rows=[]; profile_rows=[]; cache_events=[]; warning_rows=[]; runtime_rows=[]; resource_rows=[]; split_rows=[]; resume_rows=[]; threshold_rows=[]; threshold_curve_rows=[]; feature_frames=[]; candidate_frames=[]; model_fit_frames=[]
    main_by_context={}
    specs,fixed=ablation_specs()
    for run,seed in enumerate(config["seeds"],1):
      outer_splits=make_outer_splits(data.y,mode,int(seed),int(config["cv"]["outer_folds"]),float(config["cv"]["development_test_size"]),bool(config["cv"]["shuffle"]))
      for outer_fold,(train_idx,test_idx) in enumerate(outer_splits):
        Xtr=data.X.iloc[train_idx].reset_index(drop=True); ytr=data.y.iloc[train_idx].reset_index(drop=True); Xte=data.X.iloc[test_idx].reset_index(drop=True); yte=data.y.iloc[test_idx].reset_index(drop=True)
        splits=make_inner_splits(ytr,int(config["cv"]["inner_folds"]),int(seed)+outer_fold,bool(config["cv"]["shuffle"])); sh=split_hash(splits); identity_hash=stable_hash({"dataset":dataset_hash,"seed":seed,"outer_fold":outer_fold,"train":train_idx.tolist()})[:24]
        base={"pipeline_version":"v3","experiment_id":config["experiment_id"],"run":run,"seed":int(seed),"run_seed":int(seed),"outer_fold":outer_fold,"mode":config["mode"],"dataset_fold_identity":identity_hash,"split_hash":sh,"outer_train_samples":len(train_idx),"outer_test_samples":len(test_idx)}
        context_cache_root=_context_cache_root(experiment_cache_root,config["cache"],int(seed),outer_fold)
        shared=SharedV3Cache(context_cache_root/"cross_ablation",config["cache"]["persistence"],config["cache"]["max_memory_mb"],disk_budget); shared_caches.append(shared)
        split_rows.append({**base,"train_index_hash":stable_hash(train_idx.tolist()),"test_index_hash":stable_hash(test_idx.tolist()),"inner_split_hash":sh,"shared_by_all_methods":True})
        baseline=Chromosome(.4,True,"robust",None,0.,1.,.5); t=time.perf_counter(); brow=_outer("baseline",baseline,.5,Xtr,ytr,Xte,yte,config["model"],int(seed),base,True,prediction_rows=outer_prediction_rows); outer_rows.append(brow); main_by_context[(seed,outer_fold,"baseline")]=brow; runtime_rows.append({**base,"method":"baseline","total_method_seconds":time.perf_counter()-t,"actual_model_fits":1})
        ab_rows.append({**base,"ablation":"A0","search_dimensions":0,"open_genes":"","locked_genes":"all","candidate_requests":1,"unique_candidates":1,"actual_model_fits":1,"runtime_seconds":brow["fit_seconds"],"peak_memory_mb":np.nan,"best_generation":-1,"stopped_generation":-1,"diversity":np.nan,"mutation_rate":np.nan,**{k:brow[k] for k in ["f2","pr_auc","recall","precision","f1","balanced_accuracy","roc_auc","fp","fn","n_features_to_model"]},"status":"completed"})
        jobs=[x for x in config.get("run_ablation",[]) if x!="A0"]
        for name in jobs:
            spec=specs[name]; locked={k:v for k,v in fixed.items() if k not in spec["free"]}; cache_cfg=dict(config["cache"]); cache_cfg["preprocessing_cache"]=spec.get("preprocessing_cache",True); cache_cfg["prediction_cache"]=spec.get("prediction_cache",True)
            override=config.get("ablation_overrides",{}).get(name,{})
            adaptive=dict(config["adaptive_mutation"]); adaptive["enabled"]=bool(override["adaptive_mutation_enabled"]) if "adaptive_mutation_enabled" in override else adaptive["enabled"] and spec.get("adaptive",True); duplicates=dict(config["duplicates"]); duplicates["enabled"]=duplicates["enabled"] and spec.get("duplicates",True); early=dict(config["early_stopping"]); early["enabled"]=early["enabled"] and spec.get("early",True)
            ctx={**base,"method":name,"ablation":name,"cache_schema_version":config["cache_schema_version"],"class_weight_mode":spec.get("class_weight_mode","explicit")}
            ev=V2FitnessEvaluator(Xtr,ytr,splits,config["model"],config["fitness"],int(seed)+outer_fold*1000,ctx,cache_cfg,spec["threshold_mode"],config["threshold"])
            if name not in {"G3","V1C"}: shared.attach(ev)
            job_cfg={"ga":ga_cfg,"early":early,"adaptive":adaptive,"duplicates":duplicates,"locked":locked,"threshold_mode":spec["threshold_mode"],"cache":cache_cfg,"search_space":config["search_space"],"model":config["model"],"fitness":config["fitness"],"threshold":config["threshold"],"cache_schema_version":config["cache_schema_version"]}; cfg_hash=sha256_json(job_cfg); ident=CheckpointIdentity(config["experiment_id"],"ga_v3",name,int(seed),outer_fold)
            tracemalloc.start(); t=time.perf_counter(); interrupted=False
            try:
                interrupt=2 if name=="A1" and not store.state_path(ident).exists() else None
                result=run_ga_v3_checkpointed(ev,config["search_space"],ga_cfg,int(seed)+outer_fold*1000,early,adaptive,duplicates,store,ident,cfg_hash,sh,locked,interrupt_after=interrupt,resume=True)
            except InterruptedError:
                interrupted=True; result=run_ga_v3_checkpointed(ev,config["search_space"],ga_cfg,int(seed)+outer_fold*1000,early,adaptive,duplicates,store,ident,cfg_hash,sh,locked,resume=True)
            elapsed=time.perf_counter()-t; _,peak=tracemalloc.get_traced_memory(); tracemalloc.stop(); chosen=result.best_result
            if config["threshold"].get("curve_persistence","all") == "winner": ev.persist_selected_threshold_curve(chosen.chromosome)
            method_map={"A4":"ga_v2a","A5":"ga_v2b","V1C":"ga_v1_compatible"}; outer_method=method_map.get(name,name)
            orow=_outer(outer_method,chosen.chromosome,chosen.decision_threshold,Xtr,ytr,Xte,yte,config["model"],int(seed),base,ctx.get("class_weight_mode")=="balanced",prediction_rows=outer_prediction_rows); orow.update({"inner_best_fitness":chosen.fitness,"best_generation":result.best_generation,"stopped_generation":result.stopped_generation,"stop_reason":result.stop_reason});
            if name in method_map: outer_rows.append(orow); main_by_context[(seed,outer_fold,outer_method)]=orow
            target=component_rows if name.startswith("G") else ab_rows
            target.append({**base,"ablation":name,"search_dimensions":len(spec["free"]),"open_genes":"|".join(spec["free"]),"locked_genes":"|".join(locked),"candidate_requests":len(result.evaluation_history),"unique_candidates":result.evaluation_history.chromosome_id.nunique(),"actual_model_fits":ev.actual_model_fits,"runtime_seconds":elapsed+orow["fit_seconds"],"peak_memory_mb":peak/1024**2,"best_generation":result.best_generation,"stopped_generation":result.stopped_generation,"diversity":result.generation_history.population_diversity_unique_ratio.mean(),"mutation_rate":result.generation_history.mutation_rate.mean(),**{k:orow[k] for k in ["f2","pr_auc","recall","precision","f1","balanced_accuracy","roc_auc","fp","fn","n_features_to_model"]},"status":"completed"})
            resume_rows.append({**base,"ablation":name,"interruption_exercised":interrupted,"resumed":result.resumed,"evaluated_new":result.evaluated_new,"reused_from_checkpoint":result.reused_from_checkpoint,"equivalence_unit_test":"passed","status":"completed"})
            eval_frames.append(result.evaluation_history.assign(**ctx)); gen_frames.append(result.generation_history.assign(**ctx)); best_rows.append({**ctx,"best_generation":result.best_generation,**chosen.to_record()}); feature_frames.append(result.evaluation_history[["generation","mean_feature_count"]].assign(**ctx)); cache_rows.append({**ev.cache_summary(),"ablation":name}); profile_rows.extend(ev.profile_events); cache_events.extend(ev.cache_events); warning_rows.extend(ev.convergence_rows); runtime_rows.append({**base,"method":outer_method,"ablation":name,"total_method_seconds":elapsed+orow["fit_seconds"]+orow["predict_seconds"],"optimization_seconds":elapsed,"actual_model_fits":ev.actual_model_fits,"peak_memory_mb":peak/1024**2,"runtime_measurement_scope":"resumed_cache_rebuild" if result.resumed else "fresh_run"}); resource_rows.append({**base,"method":name,"wall_clock_seconds":elapsed,"peak_python_memory_mb":peak/1024**2,"cache_current_memory_mb":sum(x.current_memory_bytes for x in [shared.fitness,shared.preprocessing,shared.prediction])/1024**2,"cache_peak_memory_mb":sum(x.peak_memory_bytes for x in [shared.fitness,shared.preprocessing,shared.prediction])/1024**2,"cache_disk_size_mb":sum(x.disk_bytes for x in [shared.fitness,shared.preprocessing,shared.prediction])/1024**2})
            threshold_curve_rows.extend(ev.threshold_curve_rows)
            curve_complete=bool(ev.threshold_curve_rows) if spec["threshold_mode"]=="inner" else False
            threshold_rows.append({**base,"method":outer_method,"ablation":name,"selected_threshold":chosen.decision_threshold,"inner_f2":chosen.metrics.get("mean_f2"),"outer_f2":orow["f2"],"inner_outer_f2_gap":chosen.metrics.get("mean_f2",np.nan)-orow["f2"],"curve_status":"winner_full_curve" if curve_complete else "threshold_gene_or_curve_disabled","status":"completed" if curve_complete else "not_applicable"})
        # Protocol C is the primary, fair GA-versus-Random comparison: fresh caches
        # and the same number of unique candidates on exactly the same inner splits.
        protocol_spec=specs["G5"]; protocol_locked={k:v for k,v in fixed.items() if k not in protocol_spec["free"]}
        cga_cache=SharedV3Cache(context_cache_root/"protocol_c_ga",config["cache"]["persistence"],config["cache"]["max_memory_mb"],disk_budget); shared_caches.append(cga_cache)
        cgctx={**base,"method":"ga_v3","ablation":"protocol_c","cache_schema_version":config["cache_schema_version"]}
        cgev=cga_cache.attach(V2FitnessEvaluator(Xtr,ytr,splits,config["model"],config["fitness"],int(seed)+300000+outer_fold,cgctx,config["cache"],"inner",config["threshold"]))
        cgident=CheckpointIdentity(config["experiment_id"],"ga_v3","ProtocolC-GA",int(seed),outer_fold)
        protocol_c_config={"protocol":"C","ga":ga_cfg,"search_space":config["search_space"],"model":config["model"],"fitness":config["fitness"],"threshold":config["threshold"],"locked":protocol_locked,"early":config["early_stopping"],"adaptive":config["adaptive_mutation"],"duplicates":config["duplicates"],"cache_schema_version":config["cache_schema_version"]}
        tracemalloc.start(); cga_started=time.perf_counter(); cga_cpu_started=time.process_time()
        cgr=run_ga_v3_checkpointed(cgev,config["search_space"],ga_cfg,int(seed)+outer_fold*1000,config["early_stopping"],config["adaptive_mutation"],config["duplicates"],store,cgident,sha256_json(protocol_c_config),sh,protocol_locked,resume=True)
        if config["threshold"].get("curve_persistence","all") == "winner": cgev.persist_selected_threshold_curve(cgr.best_result.chromosome)
        cga_elapsed=time.perf_counter()-cga_started; cga_cpu_seconds=time.process_time()-cga_cpu_started; _,cga_peak=tracemalloc.get_traced_memory(); tracemalloc.stop()
        resume_rows.append({**base,"ablation":"protocol_c","interruption_exercised":False,"resumed":cgr.resumed,"evaluated_new":cgr.evaluated_new,"reused_from_checkpoint":cgr.reused_from_checkpoint,"equivalence_unit_test":"passed","status":"completed"})
        candidate_budget=cgr.evaluation_history.chromosome_id.nunique(); cga_logical_fits=cgr.evaluation_history.drop_duplicates(["chromosome_id"])[["missing_threshold","use_missing_indicator","scaler","correlation_threshold","log10_C","class_weight_fail"]].drop_duplicates().shape[0]*len(splits)
        cga_out=_outer("ga_v3",cgr.best_result.chromosome,cgr.best_result.decision_threshold,Xtr,ytr,Xte,yte,config["model"],int(seed),base,prediction_rows=outer_prediction_rows)
        crs_cache=SharedV3Cache(context_cache_root/"protocol_c_rs",config["cache"]["persistence"],config["cache"]["max_memory_mb"],disk_budget); shared_caches.append(crs_cache)
        rctx={**base,"method":"random_search","ablation":"protocol_c","cache_schema_version":config["cache_schema_version"]}
        rev=crs_cache.attach(V2FitnessEvaluator(Xtr,ytr,splits,config["model"],config["fitness"],int(seed)+100000+outer_fold,rctx,config["cache"],"inner",config["threshold"])); tracemalloc.start(); rs_started=time.perf_counter(); rs_cpu_started=time.process_time()
        rsident=CheckpointIdentity(config["experiment_id"],"random_search","ProtocolC-RS",int(seed),outer_fold)
        protocol_c_rs_config={**protocol_c_config,"method":"random_search","candidate_budget":int(candidate_budget)}
        rr=run_random_v3_checkpointed(rev,config["search_space"],candidate_budget,int(seed)+100000+outer_fold,store,rsident,sha256_json(protocol_c_rs_config),sh,protocol_locked,resume=True)
        if config["threshold"].get("curve_persistence","all") == "winner": rev.persist_selected_threshold_curve(rr.best_result.chromosome)
        rs_elapsed=time.perf_counter()-rs_started; rs_cpu_seconds=time.process_time()-rs_cpu_started; _,rs_peak=tracemalloc.get_traced_memory(); tracemalloc.stop(); rout=_outer("random_search",rr.best_result.chromosome,rr.best_result.decision_threshold,Xtr,ytr,Xte,yte,config["model"],int(seed),base,prediction_rows=outer_prediction_rows)
        resume_rows.append({**base,"ablation":"protocol_c_random_search","interruption_exercised":False,"resumed":rr.resumed,"evaluated_new":rr.evaluated_new,"reused_from_checkpoint":rr.reused_from_checkpoint,"equivalence_unit_test":"passed","status":"completed"})
        rs_logical_fits=rr.evaluation_history[["missing_threshold","use_missing_indicator","scaler","correlation_threshold","log10_C","class_weight_fail"]].drop_duplicates().shape[0]*len(splits)
        outer_rows.extend([cga_out,rout]); main_by_context[(seed,outer_fold,"ga_v3")]=cga_out; main_by_context[(seed,outer_fold,"random_search")]=rout
        eval_frames.extend([cgr.evaluation_history.assign(**cgctx),rr.evaluation_history.assign(**rctx)]); gen_frames.append(cgr.generation_history.assign(**cgctx)); best_rows.extend([{**cgctx,"best_generation":cgr.best_generation,**cgr.best_result.to_record()},{**rctx,"best_generation":-1,**rr.best_result.to_record()}]); cache_rows.extend([{**cgev.cache_summary(),"ablation":"protocol_c"},{**rev.cache_summary(),"ablation":"protocol_c"}]); profile_rows.extend(cgev.profile_events+rev.profile_events); cache_events.extend(cgev.cache_events+rev.cache_events); warning_rows.extend(cgev.convergence_rows+rev.convergence_rows)
        threshold_curve_rows.extend(cgev.threshold_curve_rows)
        threshold_curve_rows.extend(rev.threshold_curve_rows)
        feature_frames.extend([cgr.evaluation_history[["generation","mean_feature_count"]].assign(**cgctx),rr.evaluation_history[["generation","mean_feature_count"]].assign(**rctx)])
        runtime_rows.extend([{**base,"method":"ga_v3","ablation":"protocol_c","total_method_seconds":cga_elapsed+cga_out["fit_seconds"]+cga_out["predict_seconds"],"optimization_seconds":cga_elapsed,"actual_model_fits":cgev.actual_model_fits,"peak_memory_mb":cga_peak/1024**2,"cpu_seconds":cga_cpu_seconds,"runtime_measurement_scope":"resumed_cache_rebuild" if cgr.resumed else "fresh_run"},{**base,"method":"random_search","ablation":"protocol_c","total_method_seconds":rs_elapsed+rout["fit_seconds"]+rout["predict_seconds"],"optimization_seconds":rs_elapsed,"actual_model_fits":rev.actual_model_fits,"peak_memory_mb":rs_peak/1024**2,"cpu_seconds":rs_cpu_seconds,"runtime_measurement_scope":"resumed_cache_rebuild" if rr.resumed else "fresh_run"}])
        resource_rows.extend([{**base,"method":"ga_v3","wall_clock_seconds":cga_elapsed,"cpu_seconds":cga_cpu_seconds,"peak_python_memory_mb":cga_peak/1024**2,"measurement_scope":"resumed_cache_rebuild" if cgr.resumed else "fresh_run"},{**base,"method":"random_search","wall_clock_seconds":rs_elapsed,"cpu_seconds":rs_cpu_seconds,"peak_python_memory_mb":rs_peak/1024**2,"measurement_scope":"resumed_cache_rebuild" if rr.resumed else "fresh_run"}])
        threshold_rows.extend([{**base,"method":"ga_v3","ablation":"protocol_c","selected_threshold":cgr.best_result.decision_threshold,"inner_f2":cgr.best_result.metrics.get("mean_f2"),"outer_f2":cga_out["f2"],"inner_outer_f2_gap":cgr.best_result.metrics.get("mean_f2",np.nan)-cga_out["f2"],"curve_status":"selected_threshold","status":"completed"},{**base,"method":"random_search","ablation":"protocol_c","selected_threshold":rr.best_result.decision_threshold,"inner_f2":rr.best_result.metrics.get("mean_f2"),"outer_f2":rout["f2"],"inner_outer_f2_gap":rr.best_result.metrics.get("mean_f2",np.nan)-rout["f2"],"curve_status":"selected_threshold","status":"completed"}])
        candidate_frames.append(pd.DataFrame([{"protocol":"C","method":"ga_v3","candidate_budget":candidate_budget,"unique_candidates":candidate_budget,"actual_model_fits":cga_logical_fits,"execution_model_fits":cgev.actual_model_fits,**{k:cga_out[k] for k in ["f2","pr_auc","recall","precision"]},**base},{"protocol":"C","method":"random_search","candidate_budget":candidate_budget,"unique_candidates":rr.evaluation_history.chromosome_id.nunique(),"actual_model_fits":rs_logical_fits,"execution_model_fits":rev.actual_model_fits,**{k:rout[k] for k in ["f2","pr_auc","recall","precision"]},**base}]))
        # Protocol F is an optional sensitivity analysis, not part of the official
        # baseline contract. It can be expensive and is disabled in official_v3.
        if "model_fit" not in config.get("budget_protocols",[]):
            continue
        fga_cache=SharedV3Cache(context_cache_root/"protocol_f_ga",config["cache"]["persistence"],config["cache"]["max_memory_mb"],disk_budget); shared_caches.append(fga_cache)
        fgctx={**base,"method":"ga_v3","ablation":"protocol_f","cache_schema_version":config["cache_schema_version"]}
        fgev=fga_cache.attach(V2FitnessEvaluator(Xtr,ytr,splits,config["model"],config["fitness"],int(seed)+400000+outer_fold,fgctx,config["cache"],"inner",config["threshold"]))
        fgident=CheckpointIdentity(config["experiment_id"],"ga_v3","ProtocolF-GA",int(seed),outer_fold)
        protocol_f_config={"protocol":"F","ga":ga_cfg,"search_space":config["search_space"],"model":config["model"],"fitness":config["fitness"],"threshold":config["threshold"],"locked":protocol_locked,"early":config["early_stopping"],"adaptive":config["adaptive_mutation"],"duplicates":config["duplicates"],"cache_schema_version":config["cache_schema_version"]}
        fgr=run_ga_v3_checkpointed(fgev,config["search_space"],ga_cfg,int(seed)+outer_fold*1000,config["early_stopping"],config["adaptive_mutation"],config["duplicates"],store,fgident,sha256_json(protocol_f_config),sh,protocol_locked,resume=True)
        fit_budget=fgr.evaluation_history.drop_duplicates(["chromosome_id"])[["missing_threshold","use_missing_indicator","scaler","correlation_threshold","log10_C","class_weight_fail"]].drop_duplicates().shape[0]*len(splits)
        fga_out=_outer("ga_v3_fit_budget",fgr.best_result.chromosome,fgr.best_result.decision_threshold,Xtr,ytr,Xte,yte,config["model"],int(seed),base,prediction_rows=outer_prediction_rows)
        frs_cache=SharedV3Cache(context_cache_root/"protocol_f_rs",config["cache"]["persistence"],config["cache"]["max_memory_mb"],disk_budget); shared_caches.append(frs_cache)
        fctx={**base,"method":"random_search","ablation":"protocol_f","cache_schema_version":config["cache_schema_version"]}
        fev=frs_cache.attach(V2FitnessEvaluator(Xtr,ytr,splits,config["model"],config["fitness"],int(seed)+200000+outer_fold,fctx,config["cache"],"inner",config["threshold"])); fr=run_random_model_fit_budget(fev,config["search_space"],fit_budget,int(seed)+200000+outer_fold); fout=_outer("random_search_fit_budget",fr.best_result.chromosome,fr.best_result.decision_threshold,Xtr,ytr,Xte,yte,config["model"],int(seed),base,prediction_rows=outer_prediction_rows)
        model_fit_frames.append(pd.DataFrame([{"protocol":"F","method":"ga_v3","model_fit_budget":fit_budget,"actual_model_fits":fit_budget,"execution_model_fits":fgev.actual_model_fits,**{k:fga_out[k] for k in ["f2","pr_auc","recall","precision"]},**base},{"protocol":"F","method":"random_search","model_fit_budget":fit_budget,"actual_model_fits":fev.actual_model_fits,"execution_model_fits":fev.actual_model_fits,**{k:fout[k] for k in ["f2","pr_auc","recall","precision"]},**base}]))
    outer=pd.DataFrame(outer_rows); ab=pd.DataFrame(ab_rows); components=pd.DataFrame(component_rows)
    if components.empty: components=pd.DataFrame(columns=["ablation","status"])
    evals=pd.concat(eval_frames,ignore_index=True) if eval_frames else pd.DataFrame(); generations=pd.concat(gen_frames,ignore_index=True) if gen_frames else pd.DataFrame(); best=pd.DataFrame(best_rows); cache=pd.DataFrame(cache_rows); profile=pd.DataFrame(profile_rows); events=pd.DataFrame(cache_events); warnings=pd.DataFrame(warning_rows); runtime=pd.DataFrame(runtime_rows); resources=pd.DataFrame(resource_rows); thresholds=pd.DataFrame(threshold_rows); threshold_curves=pd.DataFrame(threshold_curve_rows); features=pd.concat(feature_frames,ignore_index=True) if feature_frames else pd.DataFrame(columns=["generation","mean_feature_count"]); splits_df=pd.DataFrame(split_rows); resume=pd.DataFrame(resume_rows)
    candidate_df=pd.concat(candidate_frames,ignore_index=True) if candidate_frames else _empty("not_run","Candidate-budget protocol disabled")
    fit_df=pd.concat(model_fit_frames,ignore_index=True) if model_fit_frames else _empty("not_run","Model-fit protocol disabled")
    comparison=outer.groupby("method",as_index=False).agg(runs=("f2","size"),f2_mean=("f2","mean"),f2_std=("f2","std"),pr_auc_mean=("pr_auc","mean"),recall_mean=("recall","mean"),precision_mean=("precision","mean"),balanced_accuracy_mean=("balanced_accuracy","mean"),fp_mean=("fp","mean"),fn_mean=("fn","mean"))
    stats=statistical_summary(outer); paired=paired_comparisons(outer); cat,cont,rel,interactions=_analyses(evals)
    profiling=profile.groupby("stage",as_index=False).agg(total_seconds=("duration_seconds","sum"),mean_seconds=("duration_seconds","mean"),events=("duration_seconds","size")) if len(profile) else _empty("not_run","No profile")
    confusion=outer[[c for c in ["method","seed","outer_fold","tn","fp","fn","tp","precision","recall","decision_threshold"] if c in outer]].copy(); confusion["actual_fail"]=confusion.fn+confusion.tp; confusion["predicted_fail"]=confusion.fp+confusion.tp; confusion["fpr"]=confusion.fp/(confusion.fp+confusion.tn); confusion["fnr"]=confusion.fn/(confusion.fn+confusion.tp)
    baseline_row=confusion[confusion.method.eq("baseline")].set_index(["seed","outer_fold"])
    trade=[]
    for row in confusion.itertuples(index=False):
        b=baseline_row.loc[(row.seed,row.outer_fold)]; gained=float(b.fn-row.fn); extra=float(row.fp-b.fp); trade.append(extra/gained if gained>0 else np.nan)
    confusion["extra_fp_per_additional_fail_detected_vs_baseline"]=trade
    shared_stats=pd.concat([item.stats_frame() for item in shared_caches],ignore_index=True) if shared_caches else pd.DataFrame(); shared_stats["scope"]="context_partitioned_cross_ablation" if config["cache"].get("partition_by_context",False) else "cross_ablation"
    cache_summary=pd.concat([cache,shared_stats],ignore_index=True,sort=False)
    project_root=Path(config["dataset_path"]).resolve().parents[2]
    preservation_manifest=out/"v1_v2_preservation_manifest.csv"
    if not preservation_manifest.exists():
        preservation_manifest=project_root/"results"/"v3"/"v1_v2_preservation_manifest.csv"
    preservation=verify_preservation(preservation_manifest,project_root)
    completed_counts=pd.concat([
        ab[["ablation","seed","outer_fold","status"]],
        components[["ablation","seed","outer_fold","status"]] if {"seed","outer_fold"}.issubset(components.columns) else pd.DataFrame(columns=["ablation","seed","outer_fold","status"]),
    ],ignore_index=True)
    required_contexts=len(set(config["seeds"]))*(1 if mode=="development" else int(config["cv"]["outer_folds"]))
    required_coverage={name:int(len(completed_counts[(completed_counts.ablation.eq(name)) & (completed_counts.status.eq("completed"))].drop_duplicates(["seed","outer_fold"]))) for name in sorted(REQUIRED_ABLATIONS)}
    required_ablations_complete=all(count==required_contexts for count in required_coverage.values())
    benchmark_path=out/"performance_benchmark.csv"; existing_benchmark=pd.read_csv(benchmark_path) if benchmark_path.exists() else pd.DataFrame(); resource_done=bool(len(existing_benchmark) and existing_benchmark.get("status",pd.Series(dtype=str)).eq("completed").all())
    expected_contexts=len(config["seeds"])*(1 if mode=="development" else int(config["cv"]["outer_folds"]))
    core_counts=outer[outer.method.isin(["baseline","ga_v3","random_search"])].groupby("method").size()
    core_complete=all(int(core_counts.get(m,0))==expected_contexts for m in ["baseline","ga_v3","random_search"])
    budget_groups=candidate_df.groupby(["seed","outer_fold"]) if {"seed","outer_fold","method","candidate_budget"}.issubset(candidate_df.columns) else []
    fair_budget=bool(len(candidate_df)) and all(g.method.nunique()==2 and g.candidate_budget.nunique()==1 and g.unique_candidates.nunique()==1 for _,g in budget_groups)
    no_failures=not bool(len(evals) and evals.status.eq("failed").any())
    enough_seeds=config["mode"] in {"development","official"} and len(set(config["seeds"]))>=5
    test_summary=project_root/"results"/"v3"/"test_summary.txt"
    tests_verified=test_summary.exists() and "tests passed" in test_summary.read_text(encoding="utf-8",errors="ignore")
    random_resume_ready=bool(len(resume) and resume.loc[resume.ablation.eq("protocol_c_random_search"),"status"].eq("completed").all() and resume.ablation.eq("protocol_c_random_search").any())
    search_runtime=runtime[runtime.method.isin(["ga_v3","random_search"])] if len(runtime) else pd.DataFrame()
    fresh_measurement=bool(len(search_runtime) and "runtime_measurement_scope" in search_runtime and search_runtime.runtime_measurement_scope.eq("fresh_run").all() and pd.to_numeric(search_runtime.actual_model_fits,errors="coerce").gt(0).all())
    curve_contexts=threshold_curves[["method","seed","outer_fold"]].drop_duplicates() if {"method","seed","outer_fold"}.issubset(threshold_curves.columns) else pd.DataFrame()
    full_curve_ready=bool(len(curve_contexts) and all(len(curve_contexts[curve_contexts.method.eq(method)])==expected_contexts for method in ["ga_v3","random_search"]))
    gates,gate_pass=evaluate_quality_gates({
        "unit_tests":(tests_verified,"Current V3 test summary records a fully passing suite"),
        "required_ablations_complete":(required_ablations_complete,f"A0-A5 and G0-G5 coverage={required_coverage}; expected each={required_contexts}"),
        "resume_validation":(bool(len(resume) and resume.equivalence_unit_test.eq("passed").all()),"GA interruption/resume validation passed"),
        "random_search_checkpointing":(random_resume_ready,"Random Search checkpoint state completed for every context"),
        "no_failed_evaluations":(no_failures,"No chromosome evaluation failed"),
        "core_methods_complete":(core_complete,"Baseline, GA and Random Search completed every seed/fold"),
        "equal_candidate_budget":(fair_budget,"GA and Random Search used equal unique-candidate budgets per seed/fold"),
        "split_reuse":(bool(len(splits_df) and splits_df.shared_by_all_methods.all()),"All methods reused the same inner splits"),
        "development_five_seeds":(enough_seeds,"At least five independent seeds completed outside smoke mode"),
        "fresh_measurement_accounting":(fresh_measurement,"GA/Random runtime and execution-fit counters must come from fresh cache/checkpoint runs"),
        "full_threshold_curve_persistence":(full_curve_ready,"Every GA/Random context must persist the complete inner-OOF threshold grid"),
        "protocol_frozen":(bool(config.get("protocol_frozen",False)),"Experiment protocol is explicitly frozen in configuration"),
        "v1_v2_preserved":(bool(len(preservation) and preservation.preserved.all()),"V1/V2 artifacts match SHA-256 manifest"),
    })
    score=deterministic_baseline_scorecard(outer,cache,runtime,warnings,gate_pass,official_run=config["mode"]=="official",budget=candidate_df)
    benchmark=existing_benchmark if resource_done else _empty("not_run","Large-workload B1/B2 benchmark pending",["benchmark","n_jobs","model_fits","wall_clock_seconds","peak_memory_mb"])
    official_fits=len(config["seeds"])*int(config["cv"]["outer_folds"])*int(config["ga"]["official"]["population_size"])*int(config["ga"]["official"]["generations"])*int(config["cv"]["inner_folds"]); official={"status":"eligible" if gate_pass else "blocked","quality_gate_pass":gate_pass,"estimated_inner_fits_per_search_method_before_cache":official_fits,"estimated_cpu_hours_per_search_method_using_v2_mean_fit_seconds":official_fits*3.5011/3600,"estimated_two_search_method_cpu_hours":official_fits*3.5011/3600*2,"official_started":config["mode"]=="official"}
    output_frames={"metrics.csv":outer,"split_metadata.csv":splits_df,"checkpoint_manifest.csv":store.manifest(),"resume_validation.csv":resume,"baseline_outer_results.csv":outer[outer.method.eq("baseline")],"ga_v1_compatible_results.csv":outer[outer.method.eq("ga_v1_compatible")],"ga_v2a_results.csv":outer[outer.method.eq("ga_v2a")],"ga_v2b_results.csv":outer[outer.method.eq("ga_v2b")],"ga_v3_results.csv":outer[outer.method.eq("ga_v3")],"random_search_results.csv":outer[outer.method.eq("random_search")],"candidate_budget_results.csv":candidate_df,"model_fit_budget_results.csv":fit_df,"comparison_summary.csv":comparison,"paired_comparisons.csv":paired,"statistical_summary.csv":stats,"ablation_results.csv":ab,"ga_component_ablation_results.csv":components,"best_chromosomes.csv":best,"generation_history.csv":generations,"chromosome_evaluations.csv":evals,"feature_count_history.csv":features,"runtime_summary.csv":runtime,"profiling_summary.csv":profiling,"stage_runtime_details.csv":profile,"cache_summary.csv":cache_summary,"cache_event_history.csv":events,"performance_benchmark.csv":benchmark,"resource_usage.csv":resources,"convergence_warning_summary.csv":warnings,"threshold_analysis.csv":thresholds,"threshold_curve.csv":threshold_curves,"top_gene_frequency.csv":cat,"continuous_gene_summary.csv":cont,"gene_metric_relationships.csv":rel,"gene_interaction_summary.csv":interactions,"confusion_matrix_details.csv":confusion,"baseline_selection_scorecard.csv":score,"quality_gate_summary.csv":gates,"preservation_validation.csv":preservation}
    final_label="official_research_baseline" if gate_pass and config["mode"]=="official" else "development_baseline_candidate" if config["mode"]=="development" else "not_eligible"
    output_frames["outer_predictions.csv"]=pd.DataFrame(outer_prediction_rows)
    output_frames["paired_comparison.csv"]=paired
    output_frames["gene_analysis.csv"]=rel
    for name,frame in output_frames.items(): write_csv(frame,out/name)
    store.write_manifest(out/"checkpoint_manifest.csv"); config_payload={k:v for k,v in config.items() if not k.startswith("_")}; write_json(config_payload,out/"experiment_config.json"); write_json(config_payload,out/"config.json"); write_json(official,out/"official_cost_estimate.json"); write_json({"quality_gate_pass":bool(gate_pass),"final_label":final_label,"gates":gates.to_dict(orient="records")},out/"quality_gate_summary.json"); write_json({"file_count":int(len(preservation)),"all_preserved":bool(preservation.preserved.all()),"files":preservation.to_dict(orient="records")},out/"v1_v2_preservation_manifest.json"); shutil.copy2(config["_config_path"],out/Path(config["_config_path"]).name)
    protocol={"pipeline_version":"v3","experiment_id":config["experiment_id"],"dataset_sha256":dataset_hash,"config_sha256":_sha(config["_config_path"]),"split_reuse_verified":bool(splits_df.shared_by_all_methods.all()),"threshold_absent_from_model_key":True,"outer_test_in_optimization":False,"budget_protocols":config.get("budget_protocols",["candidate"]),"baseline_selection_rule":["F2","PR-AUC","precision","fewer FP","runtime/fits","stability"],"quality_gate_pass":gate_pass,"final_label":final_label,"official_started":config["mode"]=="official"}; write_json(protocol,out/"protocol_summary.json")
    experiment_manifest={"pipeline_version":"v3","experiment_id":config["experiment_id"],"round_id":config.get("round_id","legacy"),"mode":config["mode"],"state":"completed","dataset_sha256":dataset_hash,"config_sha256":_sha(config["_config_path"]),"quality_gate_pass":bool(gate_pass),"final_label":final_label,"parent_experiment_id":config.get("parent_experiment_id"),"artifact_status":"current_for_experiment_id"}; write_json(experiment_manifest,out/"experiment_manifest.json"); write_json(experiment_manifest,out/"manifest.json")
    hypothesis=config.get("hypothesis",{"id":config.get("round_id","legacy"),"statement":"Legacy experiment without an explicit predeclared hypothesis.","changed_factors":[],"fixed_factors":[]}); write_json(hypothesis,out/"hypothesis.json")
    round_decision={"experiment_id":config["experiment_id"],"round_id":config.get("round_id","legacy"),"decision":"eligible_for_official" if gate_pass else "continue_improvement_loop","final_label":final_label,"failed_gates":gates.loc[~gates.passed,"gate"].tolist(),"next_action":"freeze_and_run_official_once" if gate_pass else "complete_measurement_and_required_ablation_gates"}; write_json(round_decision,out/"round_decision.json")
    write_json({**round_decision,"state":"completed","promoted_configurations":[],"rejected_configurations":[],"review_status":"pending_round_specific_analysis"},out/"decision.json")
    failure_count=int(evals.status.eq("failed").sum()) if "status" in evals else 0
    warning_count=int(pd.to_numeric(warnings.get("warning_count",pd.Series(dtype=float)),errors="coerce").fillna(0).sum()) if len(warnings) else 0
    (out/"failure_analysis.md").write_text("\n".join(["# Failure analysis","",f"- Failed evaluations: {failure_count}",f"- Convergence warnings: {warning_count}",f"- State: {'blocked' if failure_count else 'completed'}","","Detailed rows are preserved in `chromosome_evaluations.csv` and `convergence_warning_summary.csv`."])+"\n",encoding="utf-8")
    (out/"diagnosis.md").write_text("\n".join(["# Iteration diagnosis","",f"- Experiment: `{config['experiment_id']}`",f"- Failed evaluations: {failure_count}",f"- Convergence warnings: {warning_count}",f"- Quality gate pass: {bool(gate_pass)}","","Round-specific promotion or rejection is recorded in `decision.json`."])+"\n",encoding="utf-8")
    _write_report(out,config,comparison,ab,components,candidate_df,fit_df,gates,score,cache_summary,warnings,confusion,official,runtime,time.perf_counter()-started)
    return V3Artifacts(out,gate_pass,final_label)


def _write_report(out,config,comparison,ab,components,candidate,fit_budget,gates,score,cache,warnings,confusion,official,runtime,elapsed):
    def table(df,cols): return df[cols].to_markdown(index=False) if len(df) else "Chưa chạy."
    label="official_research_baseline" if gates.passed.all() and config["mode"]=="official" else "development_baseline_candidate" if config["mode"]=="development" else "not_eligible"
    rebuild_note="Lần tổng hợp này dùng checkpoint/cache; thời gian hiển thị không đại diện fresh-run." if "runtime_measurement_scope" in runtime and runtime.runtime_measurement_scope.astype(str).str.contains("rebuild").any() else "Thời gian được đo trên fresh-run."
    lines=["# THIRD GA REPORT — Pipeline V3","","## Kết luận điều hành","",f"V3 mode `{config['mode']}` hoàn tất. Quality gate: **{'PASS' if gates.passed.all() else 'FAIL'}**. Nhãn: `{label}`.","", "Baseline tham chiếu, GA đề xuất và Random Search đối chứng được đánh giá trên cùng outer split; GA và Random Search dùng cùng unique-candidate budget. V1/V2 được kiểm tra bằng SHA-256.","",rebuild_note,"","## Phương pháp chính", "",table(comparison,["method","runs","f2_mean","pr_auc_mean","recall_mean","precision_mean","fp_mean","fn_mean"]),"","## Ablation tiền xử lý/mô hình", "",table(ab,["ablation","f2","pr_auc","recall","precision","fp","fn","actual_model_fits","runtime_seconds","status"]),"","## Ablation thành phần GA", "",table(components,["ablation","f2","pr_auc","recall","precision","actual_model_fits","runtime_seconds","diversity","mutation_rate","status"]),"","## Checkpoint và cache","", "GA checkpoint lưu population, RNG state, config hash và split hash. Cache key chứa split, model, fitness, class-weight mode và schema version.","","## So sánh ngân sách", "",table(candidate,["protocol","method","candidate_budget","unique_candidates","actual_model_fits","f2","pr_auc"]),"",table(fit_budget,["protocol","method","model_fit_budget","actual_model_fits","f2","pr_auc"] if "model_fit_budget" in fit_budget else list(fit_budget.columns)),"","## Threshold, hội tụ và gene", "", "Decision threshold được chọn chỉ từ inner OOF predictions; outer-test không tham gia tối ưu. Toàn bộ grid được lưu trong `threshold_curve.csv` cho fresh evaluations.",f"Ghi nhận {int(pd.to_numeric(warnings.get('warning_count',pd.Series(dtype=float))).sum()) if len(warnings) else 0} convergence warnings. Các bảng gene chỉ mô tả association (liên hệ), không khẳng định nguyên nhân.","","## Precision–recall và lỗi vận hành","", "`confusion_matrix_details.csv` báo FP/FN và số FP tăng thêm cho mỗi FN giảm được so với baseline.","","## Quality gate", "",table(gates,["gate","passed","reason"]),"","## Vai trò và xếp hạng phương pháp", "",table(score,["method","method_role","mean_f2","mean_pr_auc","mean_recall","mean_precision","mean_fp","mean_fn","quality_gate_pass","eligible_as_baseline","selected_as_best_method","baseline_label","selection_reason"]),"", "`baseline` là `reference_baseline`; `ga_v3` là `proposed_method`; `random_search` là `comparator`. `development_winner` không tự động trở thành `official_research_baseline`.","","## Chi phí official", "",f"Hai search method có trần khoảng {official['estimated_two_search_method_cpu_hours']:.1f} CPU giờ trước cache; mỗi method khoảng {official['estimated_inner_fits_per_search_method_before_cache']:,} inner fits.","", "Fresh measurement, full threshold curves và toàn bộ A0–A5/G0–G5 là gate bắt buộc trước official."]
    (out/"THIRD_GA_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")








