from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .data.loader import load_dataset
from .data.split import make_inner_splits, make_outer_splits
from .optimization.chromosome import Chromosome
from .tracking.experiment_logger import write_csv, write_json
from .v2_engine import V2FitnessEvaluator, model_fit_key, preprocessing_key, stable_hash, threshold_curve
from .v3_cache import SharedV3Cache


def chromosome_from_record(record) -> Chromosome:
    values=record._asdict() if hasattr(record,"_asdict") else dict(record)
    for key in ["missing_threshold","scaler","correlation_threshold"]:
        if key in values and pd.isna(values[key]):
            values[key]=None
    return Chromosome.from_dict(values)


def _curve_rows(folds, grid, context, chromosome_id, selected_threshold):
    pooled_y=np.concatenate([item[0] for item in folds]); pooled_p=np.concatenate([item[1] for item in folds])
    pooled=threshold_curve(pooled_y,pooled_p,grid); fold_curves=[threshold_curve(y,p,grid) for y,p in folds]; rows=[]
    for index,row in enumerate(pooled):
        summary={}
        for metric in ["f2","pr_auc","recall","precision","fp","fn","tp","tn"]:
            values=np.asarray([curve[index][metric] for curve in fold_curves],dtype=float)
            summary[f"fold_{metric}_mean"]=float(np.nanmean(values)); summary[f"fold_{metric}_std"]=float(np.nanstd(values,ddof=1)) if len(values)>1 else 0.; summary[f"fold_{metric}_se"]=float(summary[f"fold_{metric}_std"]/np.sqrt(len(values)))
        rows.append({**context,"chromosome_id":chromosome_id,**row,**summary,"selected":bool(float(row["threshold"])==float(selected_threshold)),"source":"recovered_prediction_cache","curve_scope":"inner_oof_pooled","inner_fold":-1})
    for fold_index,curve in enumerate(fold_curves):
        rows.extend({**context,"chromosome_id":chromosome_id,**row,"selected":bool(float(row["threshold"])==float(selected_threshold)),"source":"recovered_prediction_cache","curve_scope":"inner_fold","inner_fold":fold_index} for row in curve)
    return rows


def _indexed_prediction(cache_roots: list[Path], chromosome: Chromosome, evaluator: V2FitnessEvaluator, fold_seeds: set[int], schema: int):
    expected_preprocessing=list(preprocessing_key(chromosome)); matches=[]
    for cache_root in cache_roots:
        if not cache_root.exists():
            continue
        for path in cache_root.rglob("*.pkl"):
            envelope=pickle.loads(path.read_bytes()); key=json.loads(envelope["key_repr"])
            if len(key)!=9:
                continue
            if key[1]!=expected_preprocessing or float(key[2])!=round(float(chromosome.log10_C),8) or float(key[3])!=round(float(chromosome.class_weight_fail),8):
                continue
            if key[4]!="explicit" or key[5]!=evaluator.model_signature or int(key[6]) not in {int(value) for value in fold_seeds} or key[7]!="v3" or int(key[8])!=int(schema):
                continue
            blob=envelope["value_blob"]
            if hashlib.sha256(blob).hexdigest()!=envelope.get("checksum"):
                raise RuntimeError(f"Cache checksum mismatch: {path}")
            matches.append(pickle.loads(blob))
    if len(matches)>1 and any(not(np.array_equal(matches[0][0],item[0]) and np.array_equal(matches[0][1],item[1])) for item in matches[1:]):
        raise RuntimeError(f"Ambiguous non-equivalent indexed prediction cache matches for fold_seeds={sorted(fold_seeds)}")
    return matches[0] if matches else None


def recover_development_threshold_curves(development_output: str|Path, output_directory: str|Path) -> tuple[pd.DataFrame,pd.DataFrame]:
    source=Path(development_output); output=Path(output_directory); output.mkdir(parents=True,exist_ok=True)
    config=json.loads((source/"experiment_config.json").read_text(encoding="utf-8-sig")); data=load_dataset(config["dataset_path"],config["target_column"],config["excluded_columns"])
    best=pd.read_csv(source/"best_chromosomes.csv"); grid=np.arange(float(config["threshold"]["grid_start"]),float(config["threshold"]["grid_stop"])+float(config["threshold"]["grid_step"])/2,float(config["threshold"]["grid_step"])).round(10)
    rows=[]; audit=[]
    for method,namespace,seed_offset in [("ga_v3","protocol_c_ga",300000),("random_search","protocol_c_rs",100000)]:
        selected=best[(best.method.eq(method)) & (best.ablation.eq("protocol_c"))]
        for record in selected.itertuples(index=False):
            seed=int(record.seed); outer_fold=int(record.outer_fold); outer_splits=make_outer_splits(data.y,"development",seed,int(config["cv"]["outer_folds"]),float(config["cv"]["development_test_size"]),bool(config["cv"]["shuffle"])); train_idx,_=outer_splits[outer_fold]; Xtr=data.X.iloc[train_idx].reset_index(drop=True); ytr=data.y.iloc[train_idx].reset_index(drop=True); splits=make_inner_splits(ytr,int(config["cv"]["inner_folds"]),seed+outer_fold,bool(config["cv"]["shuffle"])); chromosome=chromosome_from_record(record)
            context={"pipeline_version":"v3","experiment_id":config["experiment_id"],"method":method,"ablation":"protocol_c","seed":seed,"outer_fold":outer_fold,"dataset_fold_identity":record.dataset_fold_identity,"cache_schema_version":config["cache_schema_version"],"class_weight_mode":"explicit"}
            evaluator=V2FitnessEvaluator(Xtr,ytr,splits,config["model"],config["fitness"],seed+seed_offset+outer_fold,context,config["cache"],"inner",config["threshold"]); cache=SharedV3Cache(source/"cache"/config["experiment_id"]/namespace,config["cache"]["persistence"],config["cache"]["max_memory_mb"]); cache.attach(evaluator)
            folds=[]; missing=[]; indexed_folds=[]
            for fold,(train,valid) in enumerate(splits):
                fid=f"{record.dataset_fold_identity}:{fold}:{stable_hash(train.tolist())[:12]}:explicit"; key=model_fit_key(chromosome,fid,evaluator.seed+fold,"v3",int(config["cache_schema_version"]),evaluator.model_signature,"explicit")
                if key in cache.prediction:
                    probabilities,truth,_,_=cache.prediction[key]
                else:
                    shared_prediction_root=source/"cache"/config["experiment_id"]/"prediction"
                    recovered=_indexed_prediction([cache.prediction.root,shared_prediction_root],chromosome,evaluator,{evaluator.seed+fold,seed+outer_fold*1000+fold},int(config["cache_schema_version"]))
                    if recovered is None:
                        missing.append(fold); continue
                    probabilities,truth,_,_=recovered; indexed_folds.append(fold)
                folds.append((np.asarray(truth),np.asarray(probabilities)))
            status="recovered_zero_fit" if len(folds)==len(splits) else "cache_miss_no_refit"
            audit.append({"method":method,"seed":seed,"outer_fold":outer_fold,"chromosome_id":record.chromosome_id,"folds_expected":len(splits),"folds_recovered":len(folds),"indexed_fallback_folds":"|".join(map(str,indexed_folds)),"missing_folds":"|".join(map(str,missing)),"execution_model_fits":0,"status":status})
            if status=="recovered_zero_fit":
                rows.extend(_curve_rows(folds,grid,context,record.chromosome_id,float(record.decision_threshold)))
    curves=pd.DataFrame(rows); manifest=pd.DataFrame(audit); write_csv(curves,output/"recovered_threshold_curve.csv"); write_csv(manifest,output/"recovery_manifest.csv"); write_json({"source_experiment_id":config["experiment_id"],"execution_model_fits":0,"contexts_recovered":int(manifest.status.eq("recovered_zero_fit").sum()),"contexts_missing":int(manifest.status.ne("recovered_zero_fit").sum()),"outer_policy_evaluation":"unavailable_historical_outer_probabilities_not_persisted"},output/"recovery_summary.json"); return curves,manifest
