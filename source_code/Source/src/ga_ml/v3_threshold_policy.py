from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd

from .evaluation.metrics import binary_metrics
from .tracking.experiment_logger import write_csv, write_json


def _numeric(frame: pd.DataFrame) -> pd.DataFrame:
    frame=frame.copy()
    for column in ["threshold","f2","recall","precision","fp","fn","tp","tn","fold_f2_mean","fold_f2_std","fold_f2_se"]:
        if column in frame:
            frame[column]=pd.to_numeric(frame[column],errors="coerce")
    return frame


def select_threshold_policies(curve: pd.DataFrame, tolerance: float=.005, recall_drop_limit: float=.02) -> pd.DataFrame:
    """Select T0-T4 using inner evidence only; outer labels are never accepted here."""
    curve=_numeric(curve)
    if "curve_scope" in curve:
        curve=curve[curve.curve_scope.eq("inner_oof_pooled")]
    if curve.empty:
        raise ValueError("No pooled inner-OOF threshold curve rows")
    best_f2=float(curve.f2.max())
    near=curve[curve.f2.ge(best_f2-float(tolerance))].copy()
    t0=curve.sort_values(["f2","recall","precision","threshold"],ascending=[False,False,False,True]).copy()
    t0["distance_to_half"]=(t0.threshold-.5).abs()
    t0=t0.sort_values(["f2","recall","precision","distance_to_half","threshold"],ascending=[False,False,False,True,True]).iloc[0]
    t1=near.assign(distance_to_half=(near.threshold-.5).abs()).sort_values(["distance_to_half","f2","recall","precision","threshold"],ascending=[True,False,False,False,True]).iloc[0]
    recall_floor=float(t0.recall)-float(recall_drop_limit)
    aware=near[near.recall.ge(recall_floor)].copy()
    if aware.empty:
        aware=near.copy()
    aware["predicted_fail"]=aware.fp+aware.tp
    aware["distance_to_half"]=(aware.threshold-.5).abs()
    t2=aware.sort_values(["precision","predicted_fail","distance_to_half","f2","threshold"],ascending=[False,True,True,False,True]).iloc[0]
    selections=[("T0",np.nan,t0),("T1",np.nan,t1),("T2",np.nan,t2)]
    for penalty in (.1,.25):
        ranked=curve.copy(); ranked["stability_score"]=ranked.fold_f2_mean-float(penalty)*ranked.fold_f2_std; ranked["distance_to_half"]=(ranked.threshold-.5).abs()
        selections.append((f"T3_lambda_{penalty}",penalty,ranked.sort_values(["stability_score","distance_to_half","f2","threshold"],ascending=[False,True,False,True]).iloc[0]))
    best_fold=curve.sort_values(["fold_f2_mean","f2"],ascending=[False,False]).iloc[0]
    one_se=curve[curve.fold_f2_mean.ge(float(best_fold.fold_f2_mean)-float(best_fold.fold_f2_se))].copy()
    one_se["distance_to_half"]=(one_se.threshold-.5).abs()
    t4=one_se.sort_values(["distance_to_half","fold_f2_mean","f2","threshold"],ascending=[True,False,False,True]).iloc[0]
    selections.append(("T4",np.nan,t4))
    rows=[]
    for policy,penalty,row in selections:
        rows.append({"policy":policy,"lambda":penalty,"selected_threshold":float(row.threshold),"inner_f2":float(row.f2),"inner_recall":float(row.recall),"inner_precision":float(row.precision),"fold_f2_mean":float(row.fold_f2_mean),"fold_f2_std":float(row.fold_f2_std),"fold_f2_se":float(row.fold_f2_se)})
    return pd.DataFrame(rows)


def replay_threshold_policies(curves: pd.DataFrame, outer_predictions: pd.DataFrame, best_chromosomes: pd.DataFrame|None=None) -> pd.DataFrame:
    required={"method","seed","outer_fold","chromosome_id","y_true","probability"}
    if not required.issubset(outer_predictions.columns):
        raise ValueError(f"outer_predictions missing columns={sorted(required-set(outer_predictions.columns))}")
    rows=[]
    groups=outer_predictions[outer_predictions.method.isin(["ga_v3","random_search"])].groupby(["method","seed","outer_fold","chromosome_id"],dropna=False)
    for (method,seed,outer_fold,cid),predictions in groups:
        curve_cid=cid
        if best_chromosomes is not None and len(best_chromosomes):
            match=best_chromosomes[(best_chromosomes.method.eq(method)) & (pd.to_numeric(best_chromosomes.seed,errors="coerce").eq(int(seed))) & (pd.to_numeric(best_chromosomes.outer_fold,errors="coerce").eq(int(outer_fold)))]
            if "ablation" in match:
                match=match[match.ablation.eq("protocol_c")]
            if len(match):
                curve_cid=str(match.iloc[0].chromosome_id)
        else:
            context_curves=curves[(curves.method.eq(method)) & (pd.to_numeric(curves.seed,errors="coerce").eq(int(seed))) & (pd.to_numeric(curves.outer_fold,errors="coerce").eq(int(outer_fold)))]
            candidates=context_curves.chromosome_id.dropna().astype(str).unique().tolist()
            if len(candidates)==1:
                curve_cid=candidates[0]
        subset=curves[(curves.method.eq(method)) & (pd.to_numeric(curves.seed,errors="coerce").eq(int(seed))) & (pd.to_numeric(curves.outer_fold,errors="coerce").eq(int(outer_fold))) & (curves.chromosome_id.eq(curve_cid))]
        selected=select_threshold_policies(subset)
        for policy in selected.itertuples(index=False):
            metrics=binary_metrics(predictions.y_true.to_numpy(),predictions.probability.to_numpy(),policy.selected_threshold)
            rows.append({"method":method,"seed":int(seed),"outer_fold":int(outer_fold),"chromosome_id":cid,"curve_chromosome_id":curve_cid,**policy._asdict(),**{f"outer_{key}":value for key,value in metrics.items()},"execution_model_fits":0,"prediction_source":"persisted_outer_probabilities","outer_used_for_selection":False})
    return pd.DataFrame(rows)


def run_threshold_replay(input_directory: str|Path, output_directory: str|Path) -> pd.DataFrame:
    started=time.perf_counter(); source=Path(input_directory); output=Path(output_directory); output.mkdir(parents=True,exist_ok=True); (output/"checkpoints").mkdir(exist_ok=True)
    best=pd.read_csv(source/"best_chromosomes.csv") if (source/"best_chromosomes.csv").exists() else None
    results=replay_threshold_policies(pd.read_csv(source/"threshold_curve.csv"),pd.read_csv(source/"outer_predictions.csv"),best)
    write_csv(results,output/"threshold_policy_results.csv")
    write_csv(results,output/"metrics.csv"); write_csv(results,output/"threshold_analysis.csv")
    summary=results.groupby(["method","policy"],as_index=False).agg(runs=("seed","size"),mean_f2=("outer_f2","mean"),std_f2=("outer_f2","std"),mean_pr_auc=("outer_pr_auc","mean"),mean_recall=("outer_recall","mean"),mean_precision=("outer_precision","mean"),mean_fp=("outer_fp","mean"),mean_fn=("outer_fn","mean"),threshold_std=("selected_threshold","std"),execution_model_fits=("execution_model_fits","sum"))
    write_csv(summary,output/"threshold_policy_summary.csv")
    t0=results[results.policy.eq("T0")][["method","seed","outer_fold","outer_f2","outer_recall","outer_precision","outer_fp","outer_fn","selected_threshold"]].rename(columns={column:f"t0_{column}" for column in ["outer_f2","outer_recall","outer_precision","outer_fp","outer_fn","selected_threshold"]})
    paired=results.merge(t0,on=["method","seed","outer_fold"],how="left")
    for metric in ["outer_f2","outer_recall","outer_precision","outer_fp","outer_fn","selected_threshold"]:
        paired[f"delta_{metric}_vs_t0"]=pd.to_numeric(paired[metric],errors="coerce")-pd.to_numeric(paired[f"t0_{metric}"],errors="coerce")
    write_csv(paired,output/"paired_comparison.csv"); write_csv(pd.DataFrame([{"status":"not_applicable","reason":"Threshold-policy replay does not alter chromosome genes."}]),output/"gene_analysis.csv"); write_csv(pd.DataFrame([{"wall_clock_seconds":time.perf_counter()-started,"execution_model_fits":0,"peak_ram_mb":np.nan,"source":"persisted_threshold_curves_and_outer_probabilities"}]),output/"resource_usage.csv")
    experiment_id=f"v3-{output.name}"; write_json({"id":"threshold-policy-replay","statement":"A predeclared threshold rule can improve F2/FP/stability using persisted predictions and zero model fits.","changed_factors":["threshold_selection_rule"],"fixed_factors":["chromosome","model","predictions","splits"]},output/"hypothesis.json"); write_json({"tolerance":.005,"recall_drop_limit":.02,"policies":["T0","T1","T2","T3_lambda_0.1","T3_lambda_0.25","T4"],"input_directory":str(source),"execution_model_fits":0},output/"config.json"); write_json({"experiment_id":experiment_id,"round_id":output.name,"state":"completed","source":str(source),"execution_model_fits":0,"outer_used_for_selection":False},output/"manifest.json"); write_json({"experiment_id":experiment_id,"state":"completed","decision":"pending_round_specific_analysis","promoted_configurations":[],"rejected_configurations":[],"execution_model_fits":0},output/"decision.json"); (output/"diagnosis.md").write_text("# Threshold replay diagnosis\n\nRound-specific promotion/rejection is pending analysis. All policies used persisted predictions and zero model fits.\n",encoding="utf-8")
    return results
