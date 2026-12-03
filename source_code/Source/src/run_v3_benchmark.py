from __future__ import annotations
import argparse,time,tracemalloc
from pathlib import Path
import pandas as pd
from .ga_ml.v3_experiment import load_v3_config
from .ga_ml.data.loader import load_dataset
from .ga_ml.data.split import make_inner_splits,make_outer_splits
from .ga_ml.optimization.chromosome import Chromosome
from .ga_ml.tracking.experiment_logger import write_csv
from .ga_ml.v2_engine import V2FitnessEvaluator,stable_hash
from .ga_ml.v2_search import evaluate_population


def main():
 p=argparse.ArgumentParser(); p.add_argument("--config",default="configs/experiment_protocol_v3.yaml"); a=p.parse_args(); cfg=load_v3_config(a.config); d=load_dataset(cfg["dataset_path"],cfg["target_column"],cfg["excluded_columns"]); tr,_=make_outer_splits(d.y,"development",42,5,.2,True)[0]; X=d.X.iloc[tr].reset_index(drop=True); y=d.y.iloc[tr].reset_index(drop=True); splits=make_inner_splits(y,2,42)
 models=[(.5,True,"robust",None,0.,5.),(.4,False,"standard",.95,-1.,10.),(.2,True,None,.9,-2.,15.),(None,False,"robust",.99,.5,3.)]; candidates=[]
 for m in models:
  candidates.extend([Chromosome(*m,.2),Chromosome(*m,.7)])
 modes=[("B0",{"enabled":True,"chromosome_cache":True,"preprocessing_cache":False,"prediction_cache":False},{"enabled":False,"n_jobs":1}), ("B1",cfg["cache"],{"enabled":False,"n_jobs":1}), ("B2",cfg["cache"],{"enabled":True,"n_jobs":2,"limit_blas_threads":True})]; rows=[]; reference=None
 for name,cache,parallel in modes:
  context={"pipeline_version":"v3","cache_schema_version":3,"dataset_fold_identity":"v3-benchmark-fixed","method":name,"run_seed":42,"outer_fold":0}; e=V2FitnessEvaluator(X,y,splits,cfg["model"],cfg["fitness"],42,context,cache,"gene",cfg["threshold"]); tracemalloc.start(); start=time.perf_counter(); results=evaluate_population(e,candidates,parallel); elapsed=time.perf_counter()-start; _,peak=tracemalloc.get_traced_memory(); tracemalloc.stop(); signature=[(r.chromosome_id,round(r.fitness,12),round(r.metrics["mean_pr_auc"],12)) for r in results]; best=max(results,key=lambda r:r.fitness).chromosome_id
  if reference is None: reference=(signature,best)
  rows.append({"benchmark":name,"workload":"8_chromosomes_4_model_configs_2_thresholds","n_jobs":parallel["n_jobs"],"cache_mode":"none" if name=="B0" else "multilevel","status":"completed","candidate_hash":stable_hash([c.normalized_key() for c in candidates])[:16],"metric_equivalent":signature==reference[0],"best_chromosome_equivalent":best==reference[1],"chromosome_requests":e.total_requests,"model_fits":e.actual_model_fits,"wall_clock_seconds":elapsed,"peak_python_memory_mb":peak/1024**2,"preprocessing_cache_hits":e.preprocessing_hits,"prediction_cache_hits":e.prediction_hits})
 frame=pd.DataFrame(rows); b0=float(frame.loc[frame.benchmark.eq("B0"),"wall_clock_seconds"].iloc[0]); frame["speedup_vs_b0"]=b0/frame.wall_clock_seconds; out=Path(cfg["output_directory"]); write_csv(frame,out/"performance_benchmark.csv"); print(frame.to_string(index=False))
if __name__=="__main__": main()
