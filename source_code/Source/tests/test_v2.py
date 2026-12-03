from __future__ import annotations

import unittest
from dataclasses import replace
import numpy as np
import pandas as pd

from src.ga_ml.data.split import make_inner_splits
from src.ga_ml.optimization.chromosome import Chromosome
from src.ga_ml.v2_engine import V2FitnessEvaluator, choose_threshold, model_fit_key, preprocessing_key, split_hash
from src.ga_ml.v2_search import run_ga_v2

SPACE={"missing_threshold":[None,.2,.5],"use_missing_indicator":[False,True],"scaler":[None,"robust"],"correlation_threshold":[None,.95],"log10_C":[-4.,3.],"class_weight_fail":[1.,20.],"decision_threshold":[.1,.9]}
MODEL={"max_iter":200,"solver":"liblinear","penalty":"l2","tol":1e-4}
FIT={"lambda_feature":0.,"invalid_fitness":-1.}
CACHE={"enabled":True,"chromosome_cache":True,"preprocessing_cache":True,"prediction_cache":True}
GA={"population_size":4,"generations":3,"crossover_rate":.8,"mutation_rate":.2,"elite_size":1,"tournament_size":2}
EARLY={"enabled":True,"patience":1,"min_delta":2.0}
ADAPT={"enabled":True,"initial_rate":.2,"min_rate":.1,"max_rate":.5,"diversity_threshold":.5,"stagnation_generations":1}
DUP={"enabled":True,"max_resample_attempts":10}

class V2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(42); cls.X=pd.DataFrame(rng.normal(size=(80,8)),columns=list("abcdefgh")); cls.X.loc[::7,"a"]=np.nan; cls.y=pd.Series([0]*64+[1]*16); cls.splits=make_inner_splits(cls.y,2,42)
    def chrom(self,t=.3): return Chromosome(.5,True,"robust",None,0.,5.,t)
    def evaluator(self,mode="gene",seed=42): return V2FitnessEvaluator(self.X,self.y,self.splits,MODEL,FIT,seed,{"dataset_fold_identity":"train-only","method":"test","run_seed":42,"outer_fold":0},CACHE,mode,{"grid_start":.1,"grid_stop":.9,"grid_step":.1})
    def test_model_key_excludes_threshold(self):
        a,b=self.chrom(.2),self.chrom(.8); self.assertEqual(model_fit_key(a,"fold",42),model_fit_key(b,"fold",42))
    def test_threshold_variants_reuse_predictions(self):
        e=self.evaluator(); e.evaluate(self.chrom(.2)); fits=e.actual_model_fits; e.evaluate(self.chrom(.8)); self.assertEqual(e.actual_model_fits,fits); self.assertEqual(e.prediction_hits,len(self.splits))
    def test_preprocessing_cache_is_fold_scoped(self):
        e=self.evaluator(); e.evaluate(self.chrom()); keys=list(e.preprocess_cache); self.assertEqual(len(keys),len(self.splits)); self.assertEqual({k[3] for k in keys},{0,1})
    def test_outer_test_identity_absent_from_cache(self):
        e=self.evaluator(); e.evaluate(self.chrom()); self.assertTrue(all("outer-test" not in str(k) for k in list(e.preprocess_cache)+list(e.prediction_cache)))
    def test_inner_split_reuse_hash(self):
        self.assertEqual(split_hash(self.splits),split_hash(self.splits)); self.assertNotEqual(split_hash(self.splits),split_hash(make_inner_splits(self.y,2,43)))
    def test_threshold_tie_break_prefers_recall_then_precision_then_half(self):
        y=np.array([0,0,1,1]); p=np.array([.2,.4,.6,.8]); t,m=choose_threshold(y,p,np.array([.5,.6])); self.assertEqual(t,.5); self.assertEqual(m["recall"],1.)
    def test_v2b_threshold_comes_from_inner_predictions(self):
        e=self.evaluator("inner"); r=e.evaluate(self.chrom(.89)); self.assertIn(r.decision_threshold,np.arange(.1,1.,.1).round(10)); self.assertNotEqual(r.decision_threshold,.89)
        curves=pd.DataFrame(e.threshold_curve_rows)
        self.assertEqual(set(curves.curve_scope),{"inner_oof_pooled","inner_fold"})
        self.assertEqual(set(curves.inner_fold),{-1,0,1})
        pooled=curves[curves.curve_scope.eq("inner_oof_pooled")]
        self.assertTrue({"fold_f2_mean","fold_f2_std","fold_f2_se"}.issubset(pooled.columns))
        self.assertEqual(len(pooled),9)
    def test_convergence_is_recorded(self):
        e=self.evaluator(); e.evaluate(self.chrom()); self.assertEqual(len(e.convergence_rows),len(self.splits)); self.assertTrue(all("n_iter" in x for x in e.convergence_rows))
    def test_budget_accounting(self):
        e=self.evaluator(); e.evaluate(self.chrom()); e.evaluate(self.chrom()); s=e.cache_summary(); self.assertEqual(s["chromosome_requests"],2); self.assertEqual(s["fitness_cache_hits"],1); self.assertEqual(s["actual_model_fits"],2)
    def test_duplicate_control_population_size_and_mutation_bounds(self):
        e=self.evaluator(); r=run_ga_v2(e,SPACE,GA,42,{"enabled":False},ADAPT,DUP); self.assertEqual(len(r.final_population),GA["population_size"]); self.assertTrue(r.generation_history.mutation_rate.between(.1,.5).all())
    def test_early_stopping(self):
        e=self.evaluator(); r=run_ga_v2(e,SPACE,GA,42,EARLY,{"enabled":False},DUP); self.assertEqual(r.stop_reason,"early_stopping"); self.assertLess(r.stopped_generation,GA["generations"]-1)
    def test_reproducible_sequential_configuration(self):
        a=run_ga_v2(self.evaluator(seed=7),SPACE,GA,7,{"enabled":False},{"enabled":False},DUP); b=run_ga_v2(self.evaluator(seed=7),SPACE,GA,7,{"enabled":False},{"enabled":False},DUP); self.assertEqual(a.best_result.chromosome.normalized_key(),b.best_result.chromosome.normalized_key()); pd.testing.assert_frame_equal(a.generation_history,b.generation_history)
    def test_locked_genes_ablation(self):
        locked={"missing_threshold":.5,"use_missing_indicator":True,"scaler":"robust","correlation_threshold":None,"class_weight_fail":5.,"decision_threshold":.5}; r=run_ga_v2(self.evaluator(),SPACE,GA,42,{"enabled":False},{"enabled":False},DUP,locked); self.assertTrue(all(all(getattr(c,k)==v for k,v in locked.items()) for c in r.final_population))

    def test_parallel_and_sequential_equivalent(self):
        sequential=run_ga_v2(self.evaluator(seed=11),SPACE,GA,11,{"enabled":False},{"enabled":False},DUP,parallel={"enabled":False,"n_jobs":1})
        parallel=run_ga_v2(self.evaluator(seed=11),SPACE,GA,11,{"enabled":False},{"enabled":False},DUP,parallel={"enabled":True,"n_jobs":2,"limit_blas_threads":True})
        self.assertEqual(sequential.best_result.chromosome.normalized_key(),parallel.best_result.chromosome.normalized_key())
        np.testing.assert_allclose(sequential.generation_history.best_fitness,parallel.generation_history.best_fitness,rtol=0,atol=1e-12)
if __name__=="__main__": unittest.main()


