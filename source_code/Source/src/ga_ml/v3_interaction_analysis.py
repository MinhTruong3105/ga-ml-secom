from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .tracking.experiment_logger import write_csv, write_json


def _corr(rows, left, right, scope):
    a=pd.to_numeric(rows[left],errors="coerce"); b=pd.to_numeric(rows[right],errors="coerce"); valid=a.notna()&b.notna(); return {"scope":scope,"gene":left,"metric":right,"correlation":float(a[valid].corr(b[valid])) if valid.sum()>1 else np.nan,"observations":int(valid.sum()),"interpretation":"association_only_not_causal"}


def run_interaction_analysis(development_output: str|Path, threshold_iteration: str|Path, output_directory: str|Path):
    started=time.perf_counter(); source=Path(development_output); threshold_source=Path(threshold_iteration); output=Path(output_directory); output.mkdir(parents=True,exist_ok=True); (output/"checkpoints").mkdir(exist_ok=True)
    evaluations=pd.read_csv(source/"chromosome_evaluations.csv"); evaluations=evaluations[(evaluations.method.eq("ga_v3")) & (evaluations.ablation.eq("protocol_c")) & (evaluations.status.str.startswith("success",na=False))].copy(); evaluations=evaluations.sort_values(["seed","fitness"],ascending=[True,False]).drop_duplicates(["seed","outer_fold","chromosome_id"]); evaluations["class_weight_x_threshold"]=pd.to_numeric(evaluations.class_weight_fail)*pd.to_numeric(evaluations.decision_threshold)
    evaluations["class_weight_region"]=pd.cut(pd.to_numeric(evaluations.class_weight_fail),[1,3,7,12,20],include_lowest=True,labels=["1-3","3-7","7-12","12-20"]); evaluations["threshold_region"]=pd.cut(pd.to_numeric(evaluations.decision_threshold),[.1,.2,.35,.5,.9],include_lowest=True,labels=["0.10-0.20","0.21-0.35","0.36-0.50","0.51-0.90"])
    top_frames=[]
    for seed,group in evaluations.groupby("seed"):
        for label,quantile in [("top_5_percent",.95),("top_10_percent",.9),("top_20_percent",.8)]:
            top_frames.append(group[group.fitness.ge(group.fitness.quantile(quantile))].assign(subset=label))
    top=pd.concat(top_frames,ignore_index=True); top_summary=top.groupby(["subset","class_weight_region","threshold_region"],observed=True,as_index=False).agg(chromosomes=("chromosome_id","size"),seeds=("seed","nunique"),mean_inner_f2=("mean_f2","mean"),mean_inner_recall=("mean_recall","mean"),mean_inner_precision=("mean_precision","mean"),mean_class_weight=("class_weight_fail","mean"),mean_threshold=("decision_threshold","mean"))
    correlations=[]
    for gene,metric in [("class_weight_fail","mean_recall"),("class_weight_fail","mean_precision"),("class_weight_fail","mean_f2"),("decision_threshold","mean_recall"),("decision_threshold","mean_precision"),("decision_threshold","mean_f2"),("class_weight_x_threshold","mean_recall"),("class_weight_x_threshold","mean_precision"),("class_weight_x_threshold","mean_f2")]: correlations.append(_corr(evaluations,gene,metric,"all_unique_inner_chromosomes"))
    best=pd.read_csv(source/"best_chromosomes.csv"); best=best[(best.method.eq("ga_v3")) & (best.ablation.eq("protocol_c"))].copy(); outer=pd.read_csv(source/"ga_v3_results.csv"); selected=best.merge(outer[["seed","outer_fold","f2","pr_auc","recall","precision","fp","fn"]],on=["seed","outer_fold"],suffixes=("_inner","_outer")); selected["class_weight_x_threshold"]=pd.to_numeric(selected.class_weight_fail)*pd.to_numeric(selected.decision_threshold); selected["inner_outer_f2_gap"]=pd.to_numeric(selected.fitness)-pd.to_numeric(selected.f2)
    for gene,metric in [("class_weight_fail","recall"),("class_weight_fail","precision"),("class_weight_fail","fp"),("class_weight_fail","fn"),("decision_threshold","fp"),("decision_threshold","fn"),("class_weight_x_threshold","fp"),("class_weight_x_threshold","fn"),("class_weight_x_threshold","f2")]: correlations.append(_corr(selected,gene,metric,"selected_outer_configurations_only"))
    correlation_frame=pd.DataFrame(correlations); threshold_results=pd.read_csv(threshold_source/"threshold_policy_results.csv"); paired=pd.read_csv(threshold_source/"paired_comparison.csv")
    write_csv(selected,output/"metrics.csv"); write_csv(paired,output/"paired_comparison.csv"); write_csv(correlation_frame,output/"gene_analysis.csv"); write_csv(threshold_results,output/"threshold_analysis.csv"); write_csv(top_summary,output/"top_chromosome_analysis.csv"); write_csv(selected[["seed","fitness","f2","inner_outer_f2_gap","class_weight_fail","decision_threshold","fp","fn"]],output/"inner_outer_gap.csv"); write_csv(pd.DataFrame([{"wall_clock_seconds":time.perf_counter()-started,"execution_model_fits":0,"peak_ram_mb":np.nan,"source":"persisted_chromosome_history_and_threshold_replay"}]),output/"resource_usage.csv")
    experiment_id=f"v3-{output.name}"; write_json({"id":"class-weight-threshold-interaction","statement":"Class weight and threshold jointly drive the high-recall/high-FP operating point.","changed_factors":[],"analysis_only":True},output/"hypothesis.json"); write_json({"class_weight_regions":["1-3","3-7","7-12","12-20"],"threshold_regions":["0.10-0.20","0.21-0.35","0.36-0.50","0.51-0.90"],"top_subsets":[.05,.10,.20],"execution_model_fits":0},output/"config.json"); write_json({"experiment_id":experiment_id,"round_id":output.name,"state":"completed","execution_model_fits":0,"limitations":["Per-chromosome FP/FN were not persisted historically; FP/FN correlations use five selected outer configurations only.","Correlations are descriptive, not causal."]},output/"manifest.json"); write_json({"experiment_id":experiment_id,"state":"completed","decision":"pending_round_specific_analysis","execution_model_fits":0,"promoted_configurations":[],"rejected_configurations":[]},output/"decision.json"); (output/"diagnosis.md").write_text("# Class-weight × threshold diagnosis\n\nAnalysis complete with zero model fits. Round-specific decision is pending. FP/FN correlations are limited to five selected outer configurations; all relationships are descriptive only.\n",encoding="utf-8"); return correlation_frame,top_summary,selected
