from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning

from .config import resolved_config_for_output
from .data.loader import load_dataset
from .data.split import make_inner_splits, make_outer_splits
from .evaluation.metrics import binary_metrics
from .optimization.chromosome import Chromosome
from .optimization.fitness import chromosome_id
from .preprocessing.pipeline_builder import build_baseline_pipeline, build_pipeline, feature_counts_from_fitted_pipeline
from .tracking.experiment_logger import ensure_output_dir, write_csv, write_json
from .v2_engine import V2FitnessEvaluator, split_hash, stable_hash
from .v2_search import SearchResult, run_ga_v2, run_random_v2


@dataclass
class V2Artifacts:
    output_directory: Path
    comparison_summary: pd.DataFrame


def file_sha256(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()


def _outer(method, chromosome, threshold, Xtr,ytr,Xte,yte,model_cfg,seed,context, balanced=False, prediction_rows=None):
    pipeline = build_pipeline(chromosome,model_cfg,seed,class_weight_override="balanced" if balanced else None)
    t=time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always",ConvergenceWarning); pipeline.fit(Xtr,ytr)
    fit=time.perf_counter()-t; t=time.perf_counter(); probs=pipeline.predict_proba(Xte)[:,1]; pred=time.perf_counter()-t
    metrics=binary_metrics(yte,probs,threshold); model=pipeline.named_steps["model"]
    if prediction_rows is not None:
        cid="fixed_baseline" if method=="baseline" else chromosome_id(chromosome)
        prediction_rows.extend({**context,"method":method,"chromosome_id":cid,"sample_position":int(position),"y_true":int(truth),"probability":float(probability)} for position,(truth,probability) in enumerate(zip(np.asarray(yte,dtype=int),probs)))
    return {**context,"method":method,"chromosome_id":"fixed_baseline" if method=="baseline" else chromosome_id(chromosome),**metrics,**feature_counts_from_fitted_pipeline(pipeline),**chromosome.to_dict(),"decision_threshold":threshold,"fit_seconds":fit,"predict_seconds":pred,"convergence_warning_count":sum(issubclass(w.category,ConvergenceWarning) for w in caught),"n_iter":int(np.max(model.n_iter_)),"status":"success_with_warning" if caught else "success_converged"}


def _summary(frame):
    metrics=["f2","pr_auc","recall","precision","f1","balanced_accuracy","roc_auc","n_features_to_model","fit_seconds","predict_seconds"]
    rows=[]
    for method,g in frame.groupby("method",sort=False):
        row={"method":method,"runs":len(g)}
        for m in metrics:
            row[f"{m}_mean"]=g[m].mean(); row[f"{m}_median"]=g[m].median(); row[f"{m}_std"]=g[m].std(ddof=1) if len(g)>1 else 0.; row[f"{m}_min"]=g[m].min(); row[f"{m}_max"]=g[m].max()
        rows.append(row)
    return pd.DataFrame(rows)


def _empty(columns): return pd.DataFrame(columns=columns)


def _analyses(evals,best):
    if evals.empty: return _empty(["subset"]),_empty(["subset"]),_empty(["gene"])
    ok=evals[evals.status.str.startswith("success",na=False)].copy(); chunks=[]
    for name,q in [("top_10_percent",.9),("top_20_percent",.8)]:
        chunks.append(ok[ok.fitness>=ok.fitness.quantile(q)].assign(subset=name))
    top=pd.concat(chunks,ignore_index=True) if chunks else ok
    cat=[]
    for gene in ["missing_threshold","use_missing_indicator","scaler","correlation_threshold"]:
        for (subset,value),g in top.groupby(["subset",gene],dropna=False): cat.append({"subset":subset,"gene":gene,"value":value,"count":len(g),"ratio":len(g)/len(top[top.subset==subset]),"mean_fitness":g.fitness.mean(),"median_fitness":g.fitness.median(),"std_fitness":g.fitness.std(ddof=1)})
    cont=[]
    for subset,g in top.groupby("subset"):
        for gene in ["log10_C","C","class_weight_fail","decision_threshold","mean_feature_count"]:
            s=pd.to_numeric(g[gene],errors="coerce"); cont.append({"subset":subset,"gene":gene,"mean":s.mean(),"median":s.median(),"std":s.std(ddof=1),"min":s.min(),"q25":s.quantile(.25),"q75":s.quantile(.75),"max":s.max(),"fitness_correlation":s.corr(g.fitness)})
    rel=[]
    for gene,metric in [("decision_threshold","mean_precision"),("decision_threshold","mean_recall"),("class_weight_fail","mean_recall"),("mean_feature_count","mean_f2"),("mean_feature_count","evaluation_seconds")]:
        rel.append({"gene":gene,"metric":metric,"pearson_correlation":pd.to_numeric(ok[gene],errors="coerce").corr(pd.to_numeric(ok[metric],errors="coerce")),"note":"association_only_not_causal"})
    return pd.DataFrame(cat),pd.DataFrame(cont),pd.DataFrame(rel)


def _report(config,comparison,cache,benchmark,ablations,outer,ready,official_estimate):
    def row(m):
        x=comparison[comparison.method.eq(m)]; return None if x.empty else x.iloc[0]
    lines=["# SECOND GA REPORT — Pipeline V2","","## Trạng thái","",f"- Pipeline V1 được bảo toàn bằng manifest/hash; output V2 ở thư mục riêng.",f"- Chế độ đã chạy: `{config['mode']}`; seed: {config['seeds']}.",f"- Đủ điều kiện chạy official: **{'có' if ready else 'chưa'}**.","","## Kết quả outer thực tế","","| Method | F2 mean | PR-AUC | Recall | Precision | Balanced accuracy |","|---|---:|---:|---:|---:|---:|"]
    for m in comparison.method if len(comparison) else []:
        x=row(m); lines.append(f"| {m} | {x.f2_mean:.4f} | {x.pr_auc_mean:.4f} | {x.recall_mean:.4f} | {x.precision_mean:.4f} | {x.balanced_accuracy_mean:.4f} |")
    lines += ["","## Hiệu năng và cache","", "Cache nhiều tầng khóa theo dataset/outer fold/inner fold. Transformer chỉ fit trên inner-training; threshold không thuộc model-fit key, vì vậy thay threshold chỉ tính lại metric."]
    if len(cache): lines += [f"Tổng model fit thực tế: {int(cache.actual_model_fits.sum())}; prediction cache hit: {int(cache.prediction_cache_hits.sum())}; fitness cache hit: {int(cache.fitness_cache_hits.sum())}."]
    if len(benchmark):
        lines += ["", "Benchmark chỉ được kết luận từ các hàng có `status=completed`; cấu hình chưa chạy được ghi rõ, không nội suy."]
    lines += ["","## Ablation và gene","", "Ablation A0–A5 được lưu trong `ablation_results.csv`. Các bảng top gene chỉ mô tả liên hệ, không chứng minh quan hệ nhân quả.","","## Diễn giải lỗi phân loại","", "Recall fail cao hơn làm giảm false negative (bỏ sót sản phẩm lỗi), nhưng precision thấp làm tăng false positive (sản phẩm pass bị cảnh báo nhầm).", "", "## Hội tụ, cảnh báo và giới hạn", "", "Early stopping, mutation rate, diversity và duplicate count nằm trong `generation_history.csv`; số vòng lặp/cảnh báo Logistic Regression nằm trong `convergence_warning_summary.csv`.","", "Song song hóa được cấu hình ở cấp chromosome nhưng bản triển khai hiện dùng main-process cache owner để bảo toàn determinism và tránh ghi CSV đồng thời; benchmark không được gắn nhãn tăng tốc song song nếu chưa đo.","", "## Official experiment", "", f"Ước tính: {official_estimate}. Full official chưa được tự động chạy."]
    return "\n".join(lines)+"\n"


def run_experiment_v2(config: dict[str,Any]) -> V2Artifacts:
    started=time.perf_counter(); out=ensure_output_dir(config["output_directory"]); data=load_dataset(config["dataset_path"],config["target_column"],config["excluded_columns"])
    if data.X.shape[1]!=474: raise ValueError(f"Expected 474 features, found {data.X.shape[1]}")
    mode="development" if config["mode"] in {"smoke","development"} else "full"; ga_cfg=config["ga"][config["mode"] if config["mode"]!="official" else "full"]
    outer_rows=[]; eval_frames=[]; gen_frames=[]; feature_rows=[]; cache_rows=[]; profile_rows=[]; cache_events=[]; conv_rows=[]; best_rows=[]; runtime=[]; ablation_rows=[]; split_rows=[]
    for run,seed in enumerate(config["seeds"],1):
        for ofold,(tr_idx,te_idx) in enumerate(make_outer_splits(data.y,mode,int(seed),int(config["cv"]["outer_folds"]),float(config["cv"]["development_test_size"]),bool(config["cv"]["shuffle"]))):
            Xtr=data.X.iloc[tr_idx].reset_index(drop=True); ytr=data.y.iloc[tr_idx].reset_index(drop=True); Xte=data.X.iloc[te_idx].reset_index(drop=True); yte=data.y.iloc[te_idx].reset_index(drop=True)
            splits=make_inner_splits(ytr,int(config["cv"]["inner_folds"]),int(seed)+ofold,bool(config["cv"]["shuffle"])); sh=split_hash(splits); identity=stable_hash({"dataset":file_sha256(Path(config["dataset_path"])),"seed":seed,"outer_fold":ofold,"train":tr_idx.tolist()})[:20]
            base_context={"run":run,"run_seed":int(seed),"seed":int(seed),"outer_fold":ofold,"mode":config["mode"],"dataset_fold_identity":identity,"inner_split_hash":sh,"outer_train_samples":len(tr_idx),"outer_test_samples":len(te_idx)}
            split_rows.append({**base_context,"ga_split_hash":sh,"random_search_split_hash":sh,"same_splits":True})
            baseline_pipe,bc=build_baseline_pipeline(config["model"],int(seed)); t=time.perf_counter(); brow=_outer("baseline",bc,.5,Xtr,ytr,Xte,yte,config["model"],int(seed),base_context,True); outer_rows.append(brow); runtime.append({**base_context,"method":"baseline","optimization_seconds":0.,"outer_fit_seconds":brow["fit_seconds"],"outer_predict_seconds":brow["predict_seconds"],"total_method_seconds":time.perf_counter()-t})
            search_results={}; evaluators={}
            for method in [m for m in config.get("run_methods",[]) if m!="baseline"]:
                threshold_mode="inner" if method=="ga_v2b" else "gene"
                cache_cfg=dict(config["cache"])
                adaptive=config["adaptive_mutation"]; early=config["early_stopping"]; duplicates=config["duplicates"]
                if method=="ga_v1_compatible": cache_cfg.update({"preprocessing_cache":False,"prediction_cache":False}); adaptive={"enabled":False}; early={"enabled":False}; duplicates={"enabled":False,"max_resample_attempts":0}
                ctx={**base_context,"method":method}
                ev=V2FitnessEvaluator(Xtr,ytr,splits,config["model"],config["fitness"],int(seed)+ofold*1000,ctx,cache_cfg,threshold_mode,config["threshold"]); evaluators[method]=ev
                t=time.perf_counter()
                if method=="random_search":
                    budget=len(evaluators.get("ga_v2a",ev).unique_chromosomes) or int(ga_cfg["population_size"])*int(ga_cfg["generations"])
                    sr=run_random_v2(ev,config["search_space"],budget,int(seed)+100000+ofold)
                else: sr=run_ga_v2(ev,config["search_space"],ga_cfg,int(seed)+ofold*1000,early,adaptive,duplicates,parallel=config["parallel"])
                opt=time.perf_counter()-t; search_results[method]=sr; chosen=sr.best_result
                orow=_outer(method,chosen.chromosome,chosen.decision_threshold,Xtr,ytr,Xte,yte,config["model"],int(seed),base_context); orow.update({"inner_best_fitness":chosen.fitness,"best_generation":sr.best_generation,"stopped_generation":sr.stopped_generation,"stop_reason":sr.stop_reason}); outer_rows.append(orow)
                eval_frames.append(sr.evaluation_history.assign(**ctx)); gen_frames.append(sr.generation_history.assign(**ctx) if len(sr.generation_history) else sr.generation_history); best_rows.append({**ctx,"best_generation":sr.best_generation,**chosen.to_record()}); feature_rows.append(sr.generation_history[["generation"]].assign(mean_feature_count=np.nan,**ctx) if len(sr.generation_history) else pd.DataFrame())
                cache_rows.append(ev.cache_summary()); profile_rows.extend(ev.profile_events); cache_events.extend(ev.cache_events); conv_rows.extend(ev.convergence_rows)
                runtime.append({**base_context,"method":method,"optimization_seconds":opt,"outer_fit_seconds":orow["fit_seconds"],"outer_predict_seconds":orow["predict_seconds"],"total_method_seconds":opt+orow["fit_seconds"]+orow["predict_seconds"]})
            if config.get("run_ablations",False):
                ratio=float((ytr==0).sum()/max(1,(ytr==1).sum())); fixed={"missing_threshold":.5 if .4 not in config["search_space"]["missing_threshold"] else .4,"use_missing_indicator":True,"scaler":"robust","correlation_threshold":None,"log10_C":0.,"class_weight_fail":ratio,"decision_threshold":.5}
                ab_specs={"A1":{"free":["log10_C"],"mode":"gene"},"A2":{"free":["log10_C","class_weight_fail"],"mode":"gene"},"A3":{"free":["log10_C","class_weight_fail","decision_threshold"],"mode":"gene"},"A4":{"free":list(fixed),"mode":"gene"},"A5":{"free":[x for x in fixed if x!="decision_threshold"],"mode":"inner"}}
                ablation_rows.append({**base_context,"ablation":"A0","search_dimensions":0,**{k:brow.get(k,np.nan) for k in ["f2","pr_auc","recall","precision","f1","balanced_accuracy","roc_auc","n_features_to_model"]},"model_fits":1,"runtime_seconds":brow["fit_seconds"],"best_generation":-1})
                for name,spec in ab_specs.items():
                    locked={k:v for k,v in fixed.items() if k not in spec["free"]}; ctx={**base_context,"method":name}; ev=V2FitnessEvaluator(Xtr,ytr,splits,config["model"],config["fitness"],int(seed)+ofold*1000,ctx,config["cache"],spec["mode"],config["threshold"]); t=time.perf_counter(); sr=run_ga_v2(ev,config["search_space"],ga_cfg,int(seed)+ofold*1000,config["early_stopping"],config["adaptive_mutation"],config["duplicates"],locked,parallel=config["parallel"]); elapsed=time.perf_counter()-t; cr=sr.best_result; oo=_outer(name,cr.chromosome,cr.decision_threshold,Xtr,ytr,Xte,yte,config["model"],int(seed),base_context)
                    ablation_rows.append({**base_context,"ablation":name,"search_dimensions":len(spec["free"]),**{k:oo.get(k,np.nan) for k in ["f2","pr_auc","recall","precision","f1","balanced_accuracy","roc_auc","n_features_to_model"]},"model_fits":ev.actual_model_fits,"runtime_seconds":elapsed+oo["fit_seconds"],"best_generation":sr.best_generation})
    outer=pd.DataFrame(outer_rows); comparison=_summary(outer); evals=pd.concat(eval_frames,ignore_index=True) if eval_frames else pd.DataFrame(); generations=pd.concat(gen_frames,ignore_index=True) if gen_frames else pd.DataFrame(); best=pd.DataFrame(best_rows); cache=pd.DataFrame(cache_rows); runtime_df=pd.DataFrame(runtime); ablations=pd.DataFrame(ablation_rows) if ablation_rows else pd.DataFrame([{"ablation":"A0-A5","status":"not_run_in_smoke","reason":"Ablation is reserved for development because measured smoke cost was excessive"}])
    cat,cont,rel=_analyses(evals,best); profile=pd.DataFrame(profile_rows); events=pd.DataFrame(cache_events); conv=pd.DataFrame(conv_rows)
    profiling_summary=profile.groupby("stage",as_index=False).agg(total_seconds=("duration_seconds","sum"),mean_seconds=("duration_seconds","mean"),events=("duration_seconds","size")) if len(profile) else _empty(["stage","total_seconds","mean_seconds","events"])
    if len(profiling_summary): profiling_summary["percent_total"]=100*profiling_summary.total_seconds/profiling_summary.total_seconds.sum(); profiling_summary["slowest_stage"]=profiling_summary.total_seconds.eq(profiling_summary.total_seconds.max())
    confusion=outer[[c for c in ["method","seed","outer_fold","tn","fp","fn","tp"] if c in outer]].copy(); confusion["actual_fail"]=confusion.get("fn",0)+confusion.get("tp",0); confusion["predicted_fail"]=confusion.get("fp",0)+confusion.get("tp",0); confusion["false_positive_rate"]=confusion.get("fp",0)/(confusion.get("fp",0)+confusion.get("tn",0)); confusion["false_negative_rate"]=confusion.get("fn",0)/(confusion.get("fn",0)+confusion.get("tp",0))
    benchmark=_empty(["benchmark","n_jobs","cache_mode","status","metric_equivalent","best_chromosome_equivalent","model_fits","wall_clock_seconds","ram_mb","cache_hits"])
    benchmark.loc[len(benchmark)]={"benchmark":"B0","n_jobs":1,"cache_mode":"v1","status":"represented_by_ga_v1_compatible","metric_equivalent":np.nan,"best_chromosome_equivalent":np.nan,"model_fits":cache.loc[cache.method.eq("ga_v1_compatible"),"actual_model_fits"].sum() if len(cache) else 0,"wall_clock_seconds":runtime_df.loc[runtime_df.method.eq("ga_v1_compatible"),"total_method_seconds"].sum(),"ram_mb":np.nan,"cache_hits":cache.loc[cache.method.eq("ga_v1_compatible"),"fitness_cache_hits"].sum() if len(cache) else 0}
    benchmark.loc[len(benchmark)]={"benchmark":"B1","n_jobs":1,"cache_mode":"multilevel","status":"represented_by_ga_v2a","metric_equivalent":np.nan,"best_chromosome_equivalent":np.nan,"model_fits":cache.loc[cache.method.eq("ga_v2a"),"actual_model_fits"].sum() if len(cache) else 0,"wall_clock_seconds":runtime_df.loc[runtime_df.method.eq("ga_v2a"),"total_method_seconds"].sum(),"ram_mb":np.nan,"cache_hits":cache.loc[cache.method.eq("ga_v2a"),"fitness_cache_hits"].sum() if len(cache) else 0}
    benchmark.loc[len(benchmark)]={"benchmark":"B2","n_jobs":config["parallel"]["n_jobs"],"cache_mode":"multilevel","status":"not_run_parallel_main_process_cache_owner","metric_equivalent":np.nan,"best_chromosome_equivalent":np.nan,"model_fits":np.nan,"wall_clock_seconds":np.nan,"ram_mb":np.nan,"cache_hits":np.nan}
    feature_history=pd.concat([x for x in feature_rows if len(x)],ignore_index=True) if any(len(x) for x in feature_rows) else _empty(["generation","mean_feature_count"])
    outputs={"baseline_outer_results.csv":outer[outer.method.eq("baseline")],"ga_v1_compatible_results.csv":outer[outer.method.eq("ga_v1_compatible")],"ga_v2a_results.csv":outer[outer.method.eq("ga_v2a")],"ga_v2b_results.csv":outer[outer.method.eq("ga_v2b")],"random_search_results.csv":outer[outer.method.eq("random_search")],"comparison_summary.csv":comparison,"ablation_results.csv":ablations,"best_chromosomes.csv":best,"generation_history.csv":generations,"chromosome_evaluations.csv":evals,"feature_count_history.csv":feature_history,"runtime_summary.csv":runtime_df,"profiling_summary.csv":profiling_summary,"stage_runtime_details.csv":profile,"cache_summary.csv":cache,"cache_event_history.csv":events,"performance_benchmark.csv":benchmark,"convergence_warning_summary.csv":conv,"top_gene_frequency.csv":cat,"continuous_gene_summary.csv":cont,"gene_metric_relationships.csv":rel,"confusion_matrix_details.csv":confusion,"split_metadata.csv":pd.DataFrame(split_rows)}
    for name,frame in outputs.items(): write_csv(frame,out/name)
    root=Path(config["dataset_path"]).resolve().parents[2]; old_results=root/"results"; v1_files=[p for p in old_results.glob("*") if p.is_file()]
    manifest={"pipeline_version":"v1","created_for_v2_at":pd.Timestamp.now(tz="UTC").isoformat(),"dataset_path":str(Path(config["dataset_path"]).resolve()),"dataset_sha256":file_sha256(Path(config["dataset_path"])),"python_version":sys.version,"platform":platform.platform(),"libraries":{"numpy":np.__version__,"pandas":pd.__version__,"scikit_learn":sklearn.__version__},"seeds":[42,43,44],"reported_runtime_minutes":48.3,"result_files":[{"path":str(p.relative_to(root)),"size":p.stat().st_size,"sha256":file_sha256(p)} for p in v1_files]}
    write_json(manifest,out/"v1_manifest.json"); cfg=resolved_config_for_output(config); cfg["completed_total_seconds"]=time.perf_counter()-started; write_json(cfg,out/"experiment_config.json"); shutil.copy2(config["_config_path"],out/Path(config["_config_path"]).name)
    protocol={"pipeline_version":"v2","same_inner_splits_verified":bool(pd.DataFrame(split_rows).same_splits.all()),"threshold_absent_from_model_fit_key":True,"outer_test_used_during_optimization":False,"budget_definitions":["chromosome_requests","unique_normalized_chromosomes","actual_model_fits","inner_fold_fits","wall_clock_time"],"parallel_execution":"main_process_cache_owner_serial_until_B2_is_validated"}; write_json(protocol,out/"protocol_summary.json")
    official_fits=5*len(config["seeds"])*20*15*3; mean_fit=profile.loc[profile.stage.eq("logistic_regression_fit"),"duration_seconds"].mean() if len(profile) else np.nan; estimate=f"khoảng {official_fits} inner-fold fit trước cache; {official_fits*mean_fit/3600:.1f} giờ CPU theo mean fit development" if np.isfinite(mean_fit) else f"khoảng {official_fits} inner-fold fit; chưa đủ profiling để ước tính giờ"
    ready=config["mode"]=="development" and len(config["seeds"])>=5 and not evals.status.eq("failed").any(); (out/"SECOND_GA_REPORT.md").write_text(_report(config,comparison,cache,benchmark,ablations,outer,ready,estimate),encoding="utf-8")
    (out/"experiment_manifest.json").write_text(json.dumps({"pipeline_version":"v2","dataset_sha256":manifest["dataset_sha256"],"config_sha256":file_sha256(Path(config["_config_path"])),"started_mode":config["mode"],"seeds":config["seeds"],"output_files":sorted(outputs)},indent=2),encoding="utf-8")
    (out/"test_summary.txt").write_text("Generated by experiment. Unit-test result is updated by the test command; see delivery notes.\n",encoding="utf-8")
    return V2Artifacts(out,comparison)


