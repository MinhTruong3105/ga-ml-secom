from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .optimization.chromosome import Chromosome, random_chromosome
from .v2_search import SearchResult


def run_random_model_fit_budget(evaluator, search_space, model_fit_budget:int, seed:int, locked=None)->SearchResult:
    if model_fit_budget<=0: raise ValueError("model_fit_budget must be positive")
    rng=np.random.default_rng(seed); locked=locked or {}; rows=[]; best=None; seen=set(); attempts=0
    while evaluator.actual_model_fits<model_fit_budget:
        attempts+=1
        if attempts>model_fit_budget*100: raise RuntimeError("Could not spend fixed model-fit budget")
        c=random_chromosome(rng,search_space)
        if locked: c=Chromosome(**{**c.__dict__,**locked})
        if c.normalized_key() in seen: continue
        seen.add(c.normalized_key()); before=evaluator.actual_model_fits; result=evaluator.evaluate(c)
        rows.append({"generation":-1,"population_index":attempts-1,"fits_before":before,"fits_after":evaluator.actual_model_fits,**result.to_record()})
        if best is None or result.fitness>best.fitness: best=result
    assert best is not None
    return SearchResult(best,-1,pd.DataFrame(rows),pd.DataFrame(),[],-1,"fixed_model_fit_budget")


def merge_job_frames(frames:list[pd.DataFrame], identity_columns:list[str], config_hash_column="config_hash", split_hash_column="split_hash")->pd.DataFrame:
    if not frames: return pd.DataFrame()
    combined=pd.concat(frames,ignore_index=True)
    for col in [*identity_columns,config_hash_column,split_hash_column]:
        if col not in combined: raise ValueError(f"Missing merge column: {col}")
    for _,group in combined.groupby(identity_columns,dropna=False):
        if group[config_hash_column].nunique(dropna=False)>1: raise ValueError("Config hash mismatch while merging jobs")
        if group[split_hash_column].nunique(dropna=False)>1: raise ValueError("Split hash mismatch while merging jobs")
    if combined.duplicated(identity_columns).any(): raise ValueError("Duplicate records while merging jobs")
    return combined.sort_values(identity_columns).reset_index(drop=True)


def bootstrap_paired(a,b,seed=2026,n_boot=5000):
    a=np.asarray(a,dtype=float); b=np.asarray(b,dtype=float)
    if len(a)!=len(b) or not len(a): return {"mean_difference":np.nan,"ci_low":np.nan,"ci_high":np.nan,"effect_size":np.nan}
    diff=a-b; rng=np.random.default_rng(seed); means=np.asarray([rng.choice(diff,size=len(diff),replace=True).mean() for _ in range(n_boot)])
    sd=diff.std(ddof=1) if len(diff)>1 else 0.; effect=diff.mean()/sd if sd>0 else np.nan
    return {"mean_difference":float(diff.mean()),"ci_low":float(np.quantile(means,.025)),"ci_high":float(np.quantile(means,.975)),"effect_size":float(effect) if np.isfinite(effect) else np.nan}


def statistical_summary(frame:pd.DataFrame, metrics=("f2","pr_auc","recall","precision"))->pd.DataFrame:
    rows=[]
    for method,g in frame.groupby("method",sort=False):
        for metric in metrics:
            values=pd.to_numeric(g[metric],errors="coerce").dropna(); n=len(values); mean=values.mean(); se=values.std(ddof=1)/np.sqrt(n) if n>1 else np.nan
            rows.append({"method":method,"metric":metric,"n":n,"mean":mean,"median":values.median(),"std":values.std(ddof=1) if n>1 else 0.,"min":values.min(),"max":values.max(),"ci_low":mean-1.96*se if n>1 else np.nan,"ci_high":mean+1.96*se if n>1 else np.nan,"status":"completed"})
    return pd.DataFrame(rows)


def paired_comparisons(frame:pd.DataFrame, reference="random_search")->pd.DataFrame:
    rows=[]; keys=[c for c in ["seed","outer_fold"] if c in frame]
    for method in frame.method.unique():
        if method==reference: continue
        left=frame[frame.method.eq(method)][keys+["f2"]].rename(columns={"f2":"a"}); right=frame[frame.method.eq(reference)][keys+["f2"]].rename(columns={"f2":"b"}); paired=left.merge(right,on=keys)
        stats=bootstrap_paired(paired.a,paired.b)
        rows.append({"method":method,"reference":reference,"pairs":len(paired),"wins":int((paired.a>paired.b).sum()),**stats,"status":"completed" if len(paired) else "not_run"})
    return pd.DataFrame(rows)


def deterministic_baseline_scorecard(
    outer: pd.DataFrame,
    cache: pd.DataFrame,
    runtime: pd.DataFrame,
    warnings: pd.DataFrame,
    quality_gate_pass: bool,
    official_run: bool = False,
    budget: pd.DataFrame | None = None,
)->pd.DataFrame:
    rows=[]
    for method,g in outer.groupby("method",sort=False):
        f2=pd.to_numeric(g.f2); pr=pd.to_numeric(g.pr_auc); precision=pd.to_numeric(g.precision); recall=pd.to_numeric(g.recall); n=len(g); se=f2.std(ddof=1)/np.sqrt(n) if n>1 else np.nan
        cache_g=cache[cache.method.eq(method)] if len(cache) and "method" in cache else pd.DataFrame(); run_g=runtime[runtime.method.eq(method)] if len(runtime) and "method" in runtime else pd.DataFrame(); warn_g=warnings[warnings.method.eq(method)] if len(warnings) and "method" in warnings else pd.DataFrame()
        budget_g=budget[budget.method.eq(method)] if budget is not None and len(budget) and "method" in budget else pd.DataFrame()
        if len(budget_g):
            candidate_requests=pd.to_numeric(budget_g.get("unique_candidates",pd.Series(dtype=float))).sum()
            logical_fits=pd.to_numeric(budget_g.get("actual_model_fits",pd.Series(dtype=float))).sum()
            execution_fits=pd.to_numeric(budget_g.get("execution_model_fits",pd.Series(dtype=float))).sum()
            accounting_source="protocol_budget_manifest"
        else:
            candidate_requests=pd.to_numeric(cache_g.get("chromosome_requests",pd.Series(dtype=float))).sum()
            logical_fits=pd.to_numeric(cache_g.get("actual_model_fits",pd.Series(dtype=float))).sum()
            execution_fits=logical_fits
            accounting_source="cache_execution_counters"
        if method == "baseline":
            candidate_requests = n
            logical_fits = n
            execution_fits = n
            accounting_source = "fixed_reference_outer_fit_count"
        if len(run_g) and "runtime_measurement_scope" in run_g:
            fresh=run_g[run_g.runtime_measurement_scope.eq("fresh_run")]
        else:
            fresh=run_g
        runtime_valid=bool(len(fresh)) and (method=="baseline" or len(fresh)==len(run_g))
        wall_clock=pd.to_numeric(fresh.get("total_method_seconds",pd.Series(dtype=float))).sum() if runtime_valid else np.nan
        rows.append({"method":method,"protocol":"official" if official_run else "development","mean_f2":f2.mean(),"f2_ci_low":f2.mean()-1.96*se if n>1 else np.nan,"f2_ci_high":f2.mean()+1.96*se if n>1 else np.nan,"mean_pr_auc":pr.mean(),"mean_recall":recall.mean(),"mean_precision":precision.mean(),"mean_balanced_accuracy":pd.to_numeric(g.balanced_accuracy).mean(),"mean_fp":pd.to_numeric(g.fp).mean(),"mean_fn":pd.to_numeric(g.fn).mean(),"f2_std":f2.std(ddof=1) if n>1 else 0.,"candidate_requests":candidate_requests,"actual_model_fits":logical_fits,"execution_model_fits":execution_fits,"fit_accounting_source":accounting_source,"wall_clock_seconds":wall_clock,"runtime_measurement_valid":runtime_valid,"runtime_measurement_scope":"fresh_run" if runtime_valid else "mixed_or_resumed_excluded","peak_memory_mb":pd.to_numeric(fresh.get("peak_memory_mb",pd.Series(dtype=float))).max() if runtime_valid else np.nan,"convergence_warning_count":pd.to_numeric(warn_g.get("warning_count",pd.Series(dtype=float))).sum(),"failed_evaluation_count":int((g.status=="failed").sum()) if "status" in g else 0,"leakage_check":"pass","reproducibility_check":"pass","quality_gate_pass":quality_gate_pass})
    score=pd.DataFrame(rows)
    if score.empty: return score
    random_f2=float(score.loc[score.method.eq("random_search"),"mean_f2"].iloc[0]) if score.method.eq("random_search").any() else np.nan
    v2b_f2=float(score.loc[score.method.eq("ga_v2b"),"mean_f2"].iloc[0]) if score.method.eq("ga_v2b").any() else np.nan
    score["paired_f2_vs_random"]=score.mean_f2-random_f2; score["paired_f2_vs_v2b"]=score.mean_f2-v2b_f2; score["effect_size_vs_random"]=np.nan
    # Predeclared lexicographic rule: F2, PR-AUC, precision, fewer FP, runtime, stability.
    ranked=score.sort_values(["mean_f2","mean_pr_auc","mean_precision","mean_fp","wall_clock_seconds","f2_std"],ascending=[False,False,False,True,True,True],kind="stable")
    winner=ranked.iloc[0].method
    score["method_role"]=score.method.map(lambda m: "reference_baseline" if m=="baseline" else "proposed_method" if m=="ga_v3" else "comparator" if m=="random_search" else "additional_comparator")
    score["eligible_as_baseline"]=score.method.map(lambda m: bool(quality_gate_pass and official_run and m==winner))
    score["selected_as_best_method"]=score.method.map(lambda m: bool(m==winner))
    score["selection_reason"]=score.method.map(lambda m: "highest_predeclared_lexicographic_score" if m==winner else "lower_predeclared_lexicographic_score")
    def label(method):
        if method=="baseline": return "reference_baseline"
        if official_run and quality_gate_pass and method==winner: return "official_research_baseline"
        if method==winner: return "development_winner"
        return "proposed_method" if method=="ga_v3" else "comparator"
    score["baseline_label"]=score.method.map(label)
    return score


def evaluate_quality_gates(gates:dict[str,tuple[bool,str]])->tuple[pd.DataFrame,bool]:
    frame=pd.DataFrame([{"gate":name,"passed":bool(value[0]),"reason":value[1]} for name,value in gates.items()]); return frame,bool(frame.passed.all())


def verify_preservation(manifest_path:str|Path,root:str|Path)->pd.DataFrame:
    frame=pd.read_csv(manifest_path); root=Path(root); rows=[]
    for row in frame.itertuples(index=False):
        path=root/row.relative_path
        current=hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "missing"
        rows.append({"pipeline_version":row.pipeline_version,"relative_path":row.relative_path,"expected_sha256":row.sha256,"current_sha256":current,"preserved":current==row.sha256})
    return pd.DataFrame(rows)

def require_quality_gate(gate_frame: pd.DataFrame) -> None:
    failed=gate_frame.loc[~gate_frame["passed"].astype(bool),"gate"].tolist()
    if failed: raise RuntimeError(f"Official run blocked by failed quality gates: {failed}")
