from __future__ import annotations
import argparse, time, tracemalloc
from pathlib import Path
import numpy as np
import pandas as pd
from .ga_ml.config import load_config
from .ga_ml.data.loader import load_dataset
from .ga_ml.data.split import make_inner_splits, make_outer_splits
from .ga_ml.optimization.chromosome import Chromosome
from .ga_ml.tracking.experiment_logger import write_csv
from .ga_ml.v2_engine import V2FitnessEvaluator, stable_hash
from .ga_ml.v2_search import evaluate_population


def main():
    p=argparse.ArgumentParser(); p.add_argument("--config",default="configs/smoke_v2.yaml"); a=p.parse_args(); cfg=load_config(a.config)
    d=load_dataset(cfg["dataset_path"],cfg["target_column"],cfg["excluded_columns"]); tr,_=make_outer_splits(d.y,"development",42,5,.2,True)[0]
    X=d.X.iloc[tr].reset_index(drop=True); y=d.y.iloc[tr].reset_index(drop=True); splits=make_inner_splits(y,2,42)
    candidates=[Chromosome(.5,True,"robust",None,0.,5.,.2),Chromosome(.5,True,"robust",None,0.,5.,.7),Chromosome(.5,True,"robust",None,-1.,10.,.3),Chromosome(.5,True,"robust",None,-1.,10.,.8)]
    modes=[("B0",{"enabled":True,"chromosome_cache":True,"preprocessing_cache":False,"prediction_cache":False},{"enabled":False,"n_jobs":1}), ("B1",cfg["cache"],{"enabled":False,"n_jobs":1}), ("B2",cfg["cache"],{"enabled":True,"n_jobs":2,"limit_blas_threads":True})]
    rows=[]; reference=None
    for name,cache,parallel in modes:
        e=V2FitnessEvaluator(X,y,splits,cfg["model"],cfg["fitness"],42,{"dataset_fold_identity":"benchmark-fixed-split","method":name,"run_seed":42,"outer_fold":0},cache,"gene",cfg["threshold"])
        tracemalloc.start(); start=time.perf_counter(); results=evaluate_population(e,candidates,parallel); elapsed=time.perf_counter()-start; _,peak=tracemalloc.get_traced_memory(); tracemalloc.stop()
        signature=[(r.chromosome_id,round(r.fitness,12),round(r.metrics["mean_pr_auc"],12)) for r in results]; best=max(results,key=lambda r:r.fitness).chromosome_id
        if reference is None: reference=(signature,best)
        rows.append({"benchmark":name,"n_jobs":parallel["n_jobs"],"cache_mode":"v1" if name=="B0" else "multilevel","status":"completed","same_candidate_hash":stable_hash([c.normalized_key() for c in candidates])[:16],"metric_equivalent":signature==reference[0],"best_chromosome_equivalent":best==reference[1],"chromosome_requests":e.total_requests,"model_fits":e.actual_model_fits,"wall_clock_seconds":elapsed,"peak_python_memory_mb":peak/1024**2,"fitness_cache_hits":e.fitness_hits,"preprocessing_cache_hits":e.preprocessing_hits,"prediction_cache_hits":e.prediction_hits,"fits_avoided_vs_b0":0})
    for row in rows: row["fits_avoided_vs_b0"]=rows[0]["model_fits"]-row["model_fits"]
    output=Path(cfg["output_directory"]); output.mkdir(parents=True,exist_ok=True); write_csv(pd.DataFrame(rows),output/"performance_benchmark.csv"); print(pd.DataFrame(rows).to_string(index=False))
if __name__=="__main__": main()
