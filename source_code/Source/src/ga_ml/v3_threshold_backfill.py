from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from .data.loader import load_dataset
from .data.split import make_inner_splits, make_outer_splits
from .optimization.chromosome import Chromosome
from .tracking.experiment_logger import write_csv, write_json
from .v2_engine import V2FitnessEvaluator
from .v2_experiment import _outer
from .v3_cache import SharedV3Cache
from .v3_threshold_recovery import chromosome_from_record


def backfill_threshold_measurement(development_output: str|Path, recovery_output: str|Path, output_directory: str|Path):
    source=Path(development_output); recovered=Path(recovery_output); output=Path(output_directory); output.mkdir(parents=True,exist_ok=True); started=time.perf_counter()
    config=json.loads((source/"experiment_config.json").read_text(encoding="utf-8-sig")); data=load_dataset(config["dataset_path"],config["target_column"],config["excluded_columns"]); best=pd.read_csv(source/"best_chromosomes.csv"); curves=pd.read_csv(recovered/"recovered_threshold_curve.csv") if (recovered/"recovered_threshold_curve.csv").exists() else pd.DataFrame(); curve_frames=[curves]; outer_predictions=[]; audit=[]
    for method,seed_offset in [("ga_v3",300000),("random_search",100000)]:
        selected=best[(best.method.eq(method)) & (best.ablation.eq("protocol_c"))]
        for record in selected.itertuples(index=False):
            seed=int(record.seed); outer_fold=int(record.outer_fold); outer_splits=make_outer_splits(data.y,"development",seed,int(config["cv"]["outer_folds"]),float(config["cv"]["development_test_size"]),bool(config["cv"]["shuffle"])); train_idx,test_idx=outer_splits[outer_fold]; Xtr=data.X.iloc[train_idx].reset_index(drop=True); ytr=data.y.iloc[train_idx].reset_index(drop=True); Xte=data.X.iloc[test_idx].reset_index(drop=True); yte=data.y.iloc[test_idx].reset_index(drop=True); splits=make_inner_splits(ytr,int(config["cv"]["inner_folds"]),seed+outer_fold,bool(config["cv"]["shuffle"])); chromosome=chromosome_from_record(record); context={"pipeline_version":"v3","experiment_id":"v3-iteration1-measurement-backfill-20261030","method":method,"ablation":"protocol_c","seed":seed,"outer_fold":outer_fold,"dataset_fold_identity":record.dataset_fold_identity,"cache_schema_version":config["cache_schema_version"],"class_weight_mode":"explicit"}
            existing=curves[(curves.method.eq(method)) & (pd.to_numeric(curves.seed,errors="coerce").eq(seed)) & (pd.to_numeric(curves.outer_fold,errors="coerce").eq(outer_fold)) & (curves.chromosome_id.eq(record.chromosome_id))] if len(curves) else pd.DataFrame()
            inner_fits=0; inner_source="recovered_prediction_cache"
            if existing.empty:
                cache=SharedV3Cache(output/"cache"/method/config["experiment_id"],config["cache"]["persistence"],config["cache"]["max_memory_mb"]); evaluator=cache.attach(V2FitnessEvaluator(Xtr,ytr,splits,config["model"],config["fitness"],seed+seed_offset+outer_fold,context,config["cache"],"inner",config["threshold"])); evaluator.evaluate(chromosome); inner_fits=int(evaluator.actual_model_fits); fresh=pd.DataFrame(evaluator.threshold_curve_rows); fresh["source"]="fresh_measurement_backfill"; curve_frames.append(fresh); inner_source="fresh_measurement_backfill"
            before=len(outer_predictions); _outer(method,chromosome,float(record.decision_threshold),Xtr,ytr,Xte,yte,config["model"],seed,{"pipeline_version":"v3","experiment_id":"v3-iteration1-measurement-backfill-20261030","seed":seed,"outer_fold":outer_fold},prediction_rows=outer_predictions)
            audit.append({"method":method,"seed":seed,"outer_fold":outer_fold,"chromosome_id":record.chromosome_id,"inner_source":inner_source,"inner_execution_model_fits":inner_fits,"outer_execution_model_fits":1,"outer_prediction_rows":len(outer_predictions)-before,"status":"completed"})
    combined=pd.concat([frame for frame in curve_frames if len(frame)],ignore_index=True); predictions=pd.DataFrame(outer_predictions); accounting=pd.DataFrame(audit); write_csv(combined,output/"threshold_curve.csv"); write_csv(predictions,output/"outer_predictions.csv"); write_csv(accounting,output/"backfill_accounting.csv"); summary={"experiment_id":"v3-iteration1-measurement-backfill-20261030","state":"completed","inner_execution_model_fits":int(accounting.inner_execution_model_fits.sum()),"outer_execution_model_fits":int(accounting.outer_execution_model_fits.sum()),"total_execution_model_fits":int(accounting.inner_execution_model_fits.sum()+accounting.outer_execution_model_fits.sum()),"recovered_inner_contexts":int(accounting.inner_source.eq("recovered_prediction_cache").sum()),"fresh_inner_contexts":int(accounting.inner_source.eq("fresh_measurement_backfill").sum()),"outer_contexts":int(len(accounting)),"wall_clock_seconds":time.perf_counter()-started,"purpose":"one-time measurement migration; threshold policy replay after this artifact must use zero model fits"}; write_json(summary,output/"backfill_summary.json"); return combined,predictions,accounting
