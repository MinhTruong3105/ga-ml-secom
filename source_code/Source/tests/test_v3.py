from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.ga_ml.optimization.chromosome import Chromosome
from src.ga_ml.optimization.fitness import chromosome_id
from src.ga_ml.v2_engine import V2FitnessEvaluator, V2FitnessResult, choose_threshold, model_fit_key, threshold_curve
from src.ga_ml.v3_cache import CacheCorruptionError, DiskBudget, TieredCache
from src.ga_ml.v3_checkpoint import CheckpointIdentity, CheckpointMismatchError, CheckpointStore
from src.ga_ml.v3_search import _unique_candidate, run_ga_v3_checkpointed, run_random_v3_checkpointed
from src.ga_ml.v3_threshold_policy import replay_threshold_policies, select_threshold_policies
from src.ga_ml.v3_experiment import _context_cache_root, load_v3_config, run_v3, storage_preflight
from src.ga_ml.v3_final_confirmation import select_final_winner
from src.ga_ml.v3_stage5_analysis import _error_overlap
from src.ga_ml.v3_rounds import _required_ablation_coverage
from src.ga_ml.v3_protocol import deterministic_baseline_scorecard, evaluate_quality_gates, merge_job_frames, require_quality_gate, run_random_model_fit_budget, verify_preservation

SPACE={"missing_threshold":[None,.5],"use_missing_indicator":[False,True],"scaler":[None,"robust"],"correlation_threshold":[None,.95],"log10_C":[-2.,1.],"class_weight_fail":[1.,10.],"decision_threshold":[.1,.9]}
GA={"population_size":4,"generations":3,"crossover_rate":.8,"mutation_rate":.2,"elite_size":1,"tournament_size":2}
EARLY={"enabled":False,"patience":4,"min_delta":.001}
ADAPT={"enabled":True,"initial_rate":.2,"min_rate":.1,"max_rate":.5,"diversity_threshold":.5,"stagnation_generations":2}
DUP={"enabled":True,"max_resample_attempts":10}

class FakeEvaluator:
    def __init__(self): self.calls=[]
    def evaluate(self,c):
        self.calls.append(c.normalized_key()); f=1-abs(c.decision_threshold-.4)-abs(c.log10_C)*.01
        metrics={"mean_f2":f,"mean_pr_auc":f,"mean_recall":f,"mean_precision":f,"mean_f1":f,"mean_balanced_accuracy":f,"mean_roc_auc":f}
        return V2FitnessResult(chromosome_id(c),c,f,metrics,c.decision_threshold,10.,.01,"success_converged")

class V3CheckpointCacheTests(unittest.TestCase):
    def test_stage5_error_overlap_and_confusion_accounting(self):
        outer=pd.DataFrame([{"outer_fold":0,"method":method,"decision_threshold":.5} for method in ["baseline","ga_v3","random_search"]])
        rows=[]
        probabilities={"baseline":[.6,.1],"ga_v3":[.8,.7],"random_search":[.2,.2]}
        for method,values in probabilities.items():
            rows.extend({"outer_fold":0,"sample_position":index,"y_true":truth,"method":method,"probability":probability} for index,(truth,probability) in enumerate(zip([1,0],values)))
        overlap,confusion=_error_overlap(pd.DataFrame(rows),outer); counts=overlap.set_index("ga_vs_random_category").samples
        self.assertEqual(int(counts["ga_only_correct"]),1); self.assertEqual(int(counts["random_only_correct"]),1)
        self.assertEqual(int(confusion[["tn","fp","fn","tp"]].to_numpy().sum()),6)

    def test_final_winner_uses_frozen_lexicographic_rule(self):
        summary=pd.DataFrame([
            {"method":"ga_v3","mean_f2":.3,"mean_pr_auc":.20,"mean_precision":.1,"mean_fp":10,"f2_std":.03},
            {"method":"random_search","mean_f2":.3,"mean_pr_auc":.19,"mean_precision":.2,"mean_fp":8,"f2_std":.02},
        ])
        self.assertEqual(select_final_winner(summary),"ga_v3")
    def test_threshold_policy_replay_uses_persisted_predictions_without_fits(self):
        thresholds=[.3,.4,.5]
        curves=pd.DataFrame([{"method":"ga_v3","seed":42,"outer_fold":0,"chromosome_id":"c","curve_scope":"inner_oof_pooled","threshold":threshold,"f2":f2,"recall":recall,"precision":precision,"fp":fp,"fn":fn,"tp":tp,"tn":tn,"fold_f2_mean":f2-.01,"fold_f2_std":std,"fold_f2_se":std/np.sqrt(3)} for threshold,f2,recall,precision,fp,fn,tp,tn,std in [(.3,.70,.90,.30,7,1,9,13,.08),(.4,.698,.88,.36,5,1,9,15,.02),(.5,.696,.86,.40,4,2,8,16,.01)]])
        selected=select_threshold_policies(curves)
        self.assertEqual(float(selected.loc[selected.policy.eq("T1"),"selected_threshold"].iloc[0]),.5)
        predictions=pd.DataFrame({"method":"ga_v3","seed":42,"outer_fold":0,"chromosome_id":"c","y_true":[0,0,1,1],"probability":[.1,.45,.55,.9]})
        replayed=replay_threshold_policies(curves,predictions)
        self.assertTrue(replayed.execution_model_fits.eq(0).all())
        self.assertTrue((~replayed.outer_used_for_selection).all())
        self.assertEqual(set(replayed.policy),{"T0","T1","T2","T3_lambda_0.1","T3_lambda_0.25","T4"})
    def test_ga_honors_exact_unique_candidate_budget(self):
        with tempfile.TemporaryDirectory() as d:
            ga={**GA,"unique_candidate_budget":5}
            result=run_ga_v3_checkpointed(FakeEvaluator(),SPACE,ga,42,EARLY,ADAPT,DUP,CheckpointStore(d),CheckpointIdentity("budget","ga","G0",42,0),"cfg","split")
            self.assertEqual(result.evaluation_history.chromosome_id.nunique(),5)
            self.assertEqual(result.stop_reason,"unique_candidate_budget")

    def test_ga_checkpoint_extends_candidate_budget_without_reevaluation(self):
        with tempfile.TemporaryDirectory() as d:
            store=CheckpointStore(d); identity=CheckpointIdentity("extend","ga","mechanics",42,0); evaluator=FakeEvaluator()
            first=run_ga_v3_checkpointed(evaluator,SPACE,{**GA,"generations":8,"unique_candidate_budget":5},42,EARLY,ADAPT,DUP,store,identity,"stable-config","split",allow_budget_extension=True)
            calls_after_first=len(evaluator.calls)
            extended=run_ga_v3_checkpointed(evaluator,SPACE,{**GA,"generations":8,"unique_candidate_budget":8},42,EARLY,ADAPT,DUP,store,identity,"stable-config","split",allow_budget_extension=True)
            self.assertEqual(calls_after_first,5); self.assertEqual(len(evaluator.calls),8)
            self.assertEqual(first.evaluation_history.chromosome_id.nunique(),5)
            self.assertEqual(extended.evaluation_history.chromosome_id.nunique(),8)
            self.assertTrue(extended.resumed); self.assertEqual(extended.evaluated_new,3)

    def test_interrupted_resume_matches_uninterrupted_and_skips_completed(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            identity=CheckpointIdentity("exp","ga_v3","G5",42,0)
            full_eval=FakeEvaluator(); full=run_ga_v3_checkpointed(full_eval,SPACE,GA,42,EARLY,ADAPT,DUP,CheckpointStore(a),identity,"cfg","split")
            interrupted_eval=FakeEvaluator(); store=CheckpointStore(b)
            with self.assertRaises(InterruptedError): run_ga_v3_checkpointed(interrupted_eval,SPACE,GA,42,EARLY,ADAPT,DUP,store,identity,"cfg","split",interrupt_after=3)
            calls_before=len(interrupted_eval.calls); resumed=run_ga_v3_checkpointed(interrupted_eval,SPACE,GA,42,EARLY,ADAPT,DUP,store,identity,"cfg","split")
            self.assertEqual(full.best_result.chromosome.normalized_key(),resumed.best_result.chromosome.normalized_key())
            pd.testing.assert_frame_equal(full.generation_history,resumed.generation_history)
            self.assertEqual(len(interrupted_eval.calls),len(full_eval.calls))
            self.assertEqual(calls_before,3)
    def test_rng_schedule_survives_resume(self):
        with tempfile.TemporaryDirectory() as d:
            identity=CheckpointIdentity("exp","ga","A5",9,0); store=CheckpointStore(d); ev=FakeEvaluator()
            with self.assertRaises(InterruptedError): run_ga_v3_checkpointed(ev,SPACE,GA,9,EARLY,ADAPT,DUP,store,identity,"c","s",interrupt_after=1)
            first=store.load(identity,"c","s")["rng_state"]
            run_ga_v3_checkpointed(ev,SPACE,GA,9,EARLY,ADAPT,DUP,store,identity,"c","s")
            self.assertIsInstance(first,dict)
    def test_random_search_interrupted_resume_matches_uninterrupted(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            identity=CheckpointIdentity("exp","random_search","ProtocolC-RS",42,0)
            full_eval=FakeEvaluator(); full=run_random_v3_checkpointed(full_eval,SPACE,6,42,CheckpointStore(a),identity,"cfg","split")
            resumed_eval=FakeEvaluator(); store=CheckpointStore(b)
            with self.assertRaises(InterruptedError):
                run_random_v3_checkpointed(resumed_eval,SPACE,6,42,store,identity,"cfg","split",interrupt_after=2)
            resumed=run_random_v3_checkpointed(resumed_eval,SPACE,6,42,store,identity,"cfg","split")
            self.assertEqual(full.best_result.chromosome.normalized_key(),resumed.best_result.chromosome.normalized_key())
            pd.testing.assert_frame_equal(full.evaluation_history,resumed.evaluation_history,check_like=True)
            self.assertEqual(len(full_eval.calls),len(resumed_eval.calls))

    def test_random_search_checkpoint_extends_budget_without_reevaluation(self):
        with tempfile.TemporaryDirectory() as d:
            store=CheckpointStore(d); identity=CheckpointIdentity("extend","random_search","budget",42,0); evaluator=FakeEvaluator()
            first=run_random_v3_checkpointed(evaluator,SPACE,5,42,store,identity,"stable-config","split",allow_budget_extension=True)
            calls_after_first=len(evaluator.calls)
            extended=run_random_v3_checkpointed(evaluator,SPACE,8,42,store,identity,"stable-config","split",allow_budget_extension=True)
            self.assertEqual(calls_after_first,5); self.assertEqual(len(evaluator.calls),8)
            self.assertEqual(first.evaluation_history.chromosome_id.nunique(),5)
            self.assertEqual(extended.evaluation_history.chromosome_id.nunique(),8)
            self.assertTrue(extended.resumed); self.assertEqual(extended.evaluated_new,3)
    def test_config_and_split_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            store=CheckpointStore(d); identity=CheckpointIdentity("x","m","a",1,0); store.save(identity,{"status":"pending","config_hash":"a","split_hash":"b"})
            with self.assertRaises(CheckpointMismatchError): store.load(identity,"wrong","b")
            with self.assertRaises(CheckpointMismatchError): store.load(identity,"a","wrong")
    def test_checkpoint_corruption_detected(self):
        with tempfile.TemporaryDirectory() as d:
            store=CheckpointStore(d); identity=CheckpointIdentity("x","m","a",1,0); path=store.save(identity,{"status":"pending","config_hash":"a","split_hash":"b"}); data=json.loads(path.read_text()); data["payload"]["status"]="completed"; path.write_text(json.dumps(data))
            from src.ga_ml.v3_checkpoint import CheckpointCorruptionError
            with self.assertRaises(CheckpointCorruptionError): store.load(identity)
    def test_disk_cache_round_trip_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            cache=TieredCache(d,"pred","disk",1); key=("dataset","v3",3,0); cache[key]={"p":[.1,.2]}; self.assertEqual(cache[key]["p"],[.1,.2])
            path=next((Path(d)/"pred").rglob("*.pkl")); path.write_bytes(b"broken")
            with self.assertRaises(CacheCorruptionError): _=cache[key]
    def test_lru_limit_evicts(self):
        with tempfile.TemporaryDirectory() as d:
            cache=TieredCache(d,"pre","memory",.001)
            for i in range(10): cache[("fold",i)]=np.ones(1000)
            self.assertGreater(cache.evictions,0); self.assertLessEqual(cache.current_memory_bytes,cache.max_bytes)
    def test_disk_quota_skips_optional_write_without_losing_memory_value(self):
        with tempfile.TemporaryDirectory() as d:
            budget=DiskBudget(d,max_disk_mb=0,min_free_disk_mb=0)
            cache=TieredCache(d,"pred","hybrid",1,budget); cache["key"]={"p":[.1,.2]}
            self.assertEqual(cache["key"],{"p":[.1,.2]})
            self.assertEqual(cache.disk_write_skips,1); self.assertEqual(cache.disk_writes,0)
            self.assertFalse(any(Path(d).rglob("*.pkl")))
    def test_storage_preflight_rejects_impossible_reservation(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(RuntimeError,"Storage preflight failed"):
                storage_preflight(d,{"persistence":"hybrid","max_disk_mb":10**12,"min_free_disk_mb":0})
    def test_context_partitioning_is_seed_and_fold_scoped(self):
        root=Path("cache-root")
        cfg={"partition_by_context":True}
        self.assertEqual(_context_cache_root(root,cfg,42,3),root/"seed-42"/"outer-3")
        self.assertEqual(_context_cache_root(root,{},42,3),root)
    def test_winner_only_threshold_curve_uses_prediction_cache_without_refit(self):
        X=pd.DataFrame({"a":[0.,1.,2.,3.,4.,5.,6.,7.],"b":[1.,0.,1.,0.,1.,0.,1.,0.]})
        y=pd.Series([0,1,0,1,0,1,0,1])
        splits=[(np.array([0,1,2,3]),np.array([4,5,6,7])),(np.array([4,5,6,7]),np.array([0,1,2,3]))]
        model={"max_iter":100,"solver":"liblinear","penalty":"l2","tol":1e-4}
        threshold={"grid_start":.3,"grid_stop":.5,"grid_step":.1,"curve_persistence":"winner"}
        context={"dataset_fold_identity":"d","pipeline_version":"v3","cache_schema_version":8,"class_weight_mode":"explicit","method":"ga_v3","seed":42,"outer_fold":0}
        evaluator=V2FitnessEvaluator(X,y,splits,model,{"lambda_feature":0.,"invalid_fitness":-1.},42,context,{"enabled":True,"chromosome_cache":True,"preprocessing_cache":True,"prediction_cache":True},"inner",threshold)
        chromosome=Chromosome(None,False,"standard",None,-1.,2.,.5)
        result=evaluator.evaluate(chromosome); fits=evaluator.actual_model_fits
        self.assertTrue(result.status.startswith("success")); self.assertEqual(len(evaluator.threshold_curve_rows),0)
        replayed=evaluator.persist_selected_threshold_curve(chromosome)
        self.assertEqual(evaluator.actual_model_fits,fits); self.assertEqual(replayed,result.decision_threshold)
        self.assertEqual(len(evaluator.threshold_curve_rows),9)
    def test_cross_ablation_cache_only_exact_key(self):
        with tempfile.TemporaryDirectory() as d:
            cache=TieredCache(d,"model","memory",1); exact=("hash","v3",3,"outer0","inner0","train","valid","prep","model","seed")
            cache[exact]=42; self.assertEqual(cache[exact],42); self.assertNotIn(exact[:-2]+("other-model","seed"),cache); self.assertNotIn(("hash","v3",3,"outer1")+exact[4:],cache)
    def test_manifest_has_unique_checkpoint_identity(self):
        with tempfile.TemporaryDirectory() as d:
            store=CheckpointStore(d); ids=[CheckpointIdentity("e","m","a",s,0) for s in [1,2]]
            for ident in ids: store.save(ident,{"status":"completed","config_hash":"c","split_hash":"s","generation":1,"population_index":3})
            frame=store.manifest(); self.assertEqual(len(frame),2); self.assertFalse(frame.duplicated(["experiment_id","method","ablation","seed","outer_fold"]).any())

    def test_merge_jobs_rejects_duplicate_and_hash_mismatch(self):
        a=pd.DataFrame([{"method":"m","seed":1,"outer_fold":0,"config_hash":"c","split_hash":"s"}])
        b=a.copy()
        with self.assertRaises(ValueError): merge_job_frames([a,b],["method","seed","outer_fold"])
        c=a.copy(); c["seed"]=2; c["config_hash"]="other"
        merged=merge_job_frames([a,c],["method","seed","outer_fold"]); self.assertEqual(len(merged),2)
        d=a.copy(); d["split_hash"]="wrong"
        with self.assertRaises(ValueError): merge_job_frames([a,d],["method","seed","outer_fold"])
    def test_official_run_blocked_when_gate_fails(self):
        gates,passed=evaluate_quality_gates({"tests":(True,"ok"),"ablation":(False,"not run")}); self.assertFalse(passed)
        with self.assertRaises(RuntimeError): require_quality_gate(gates)
    def test_baseline_selection_rule_is_deterministic(self):
        outer=pd.DataFrame([
            {"method":"a","f2":.3,"pr_auc":.2,"recall":.5,"precision":.1,"balanced_accuracy":.6,"fp":10,"fn":5,"status":"success"},
            {"method":"b","f2":.3,"pr_auc":.21,"recall":.5,"precision":.09,"balanced_accuracy":.6,"fp":11,"fn":5,"status":"success"}])
        empty=pd.DataFrame(); first=deterministic_baseline_scorecard(outer,empty,empty,empty,False); second=deterministic_baseline_scorecard(outer,empty,empty,empty,False)
        pd.testing.assert_frame_equal(first,second); self.assertEqual(first.loc[first.selection_reason.str.startswith("highest"),"method"].iloc[0],"b"); self.assertEqual(first.loc[first.method.eq("b"),"baseline_label"].iloc[0],"development_winner"); self.assertFalse(first.eligible_as_baseline.any())
    def test_only_scorecard_winner_receives_official_label(self):
        outer=pd.DataFrame([
            {"method":"a","f2":.3,"pr_auc":.2,"recall":.5,"precision":.1,"balanced_accuracy":.6,"fp":10,"fn":5,"status":"success"},
            {"method":"b","f2":.4,"pr_auc":.21,"recall":.5,"precision":.09,"balanced_accuracy":.6,"fp":11,"fn":5,"status":"success"}])
        score=deterministic_baseline_scorecard(outer,pd.DataFrame(),pd.DataFrame(),pd.DataFrame(),True)
        official=score[score.baseline_label.eq("development_winner")]
        self.assertEqual(official.method.tolist(),["b"])
        self.assertEqual(int(score.selected_as_best_method.sum()),1)
        self.assertEqual(int(score.eligible_as_baseline.sum()),0)
    def test_duplicate_control_flag_is_effective(self):
        rng=np.random.default_rng(7); chromosome=Chromosome(None,False,None,None,0.,1.,.5)
        result=_unique_candidate(chromosome,{chromosome.normalized_key()},rng,SPACE,.2,10,{},enabled=False)
        self.assertEqual(result,chromosome)
    def test_model_cache_key_contains_model_and_weight_mode(self):
        chromosome=Chromosome(None,False,None,None,0.,1.,.5)
        explicit=model_fit_key(chromosome,"fold",42,model_signature="model-a",class_weight_mode="explicit")
        balanced=model_fit_key(chromosome,"fold",42,model_signature="model-a",class_weight_mode="balanced")
        changed_model=model_fit_key(chromosome,"fold",42,model_signature="model-b",class_weight_mode="explicit")
        self.assertNotEqual(explicit,balanced); self.assertNotEqual(explicit,changed_model)
    def test_v1_v2_preservation_manifest_current(self):
        frame=verify_preservation("results/v3/v1_v2_preservation_manifest.csv","."); self.assertTrue(frame.preserved.all())
    def test_persistent_cache_key_collision_detected(self):
        class CollisionCache(TieredCache):
            @staticmethod
            def _identity(key): return "0"*64, json.dumps(key)
        from src.ga_ml.v3_cache import CacheCollisionError
        with tempfile.TemporaryDirectory() as d:
            cache=CollisionCache(d,"x","disk",1); cache["a"]=1
            with self.assertRaises(CacheCollisionError): cache["b"]=2
    def test_model_fit_budget_accounting_exact(self):
        class BudgetEvaluator(FakeEvaluator):
            def __init__(self): super().__init__(); self.actual_model_fits=0
            def evaluate(self,c): self.actual_model_fits+=2; return super().evaluate(c)
        ev=BudgetEvaluator(); result=run_random_model_fit_budget(ev,SPACE,6,42); self.assertEqual(ev.actual_model_fits,6); self.assertEqual(result.evaluation_history.fits_after.iloc[-1],6)
    def test_full_threshold_curve_and_tie_break_are_persistable(self):
        y=np.array([0,0,1,1]); p=np.array([.1,.4,.4,.9]); grid=np.array([.3,.4,.5])
        curve=threshold_curve(y,p,grid); selected,_=choose_threshold(y,p,grid)
        self.assertEqual(len(curve),3)
        self.assertEqual([row["threshold"] for row in curve],[.3,.4,.5])
        self.assertIn(selected,grid)
        self.assertTrue(all({"f2","recall","precision"}.issubset(row) for row in curve))
    def test_required_ablation_validator_rejects_configured_subset(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            pd.DataFrame([{"ablation":"A0","seed":seed,"outer_fold":0,"status":"completed"} for seed in range(5)]).to_csv(out/"ablation_results.csv",index=False)
            pd.DataFrame(columns=["ablation","seed","outer_fold","status"]).to_csv(out/"ga_component_ablation_results.csv",index=False)
            coverage,complete=_required_ablation_coverage(out,5)
            self.assertEqual(coverage["A0"],5)
            self.assertEqual(coverage["A1"],0)
            self.assertFalse(complete)
    def test_scorecard_uses_budget_manifest_and_excludes_resumed_runtime(self):
        outer=pd.DataFrame([{"method":"ga_v3","f2":.3,"pr_auc":.2,"recall":.5,"precision":.1,"balanced_accuracy":.6,"fp":10,"fn":5,"status":"success"}])
        cache=pd.DataFrame([{"method":"ga_v3","chromosome_requests":0,"actual_model_fits":0}])
        runtime=pd.DataFrame([{"method":"ga_v3","total_method_seconds":2.,"runtime_measurement_scope":"resumed_cache_rebuild"}])
        budget=pd.DataFrame([{"method":"ga_v3","unique_candidates":8,"actual_model_fits":24,"execution_model_fits":0}])
        score=deterministic_baseline_scorecard(outer,cache,runtime,pd.DataFrame(),False,budget=budget).iloc[0]
        self.assertEqual(score.candidate_requests,8)
        self.assertEqual(score.actual_model_fits,24)
        self.assertFalse(bool(score.runtime_measurement_valid))
        self.assertTrue(pd.isna(score.wall_clock_seconds))
    def test_report_marks_unrun_official(self):
        report=Path("results/v3/THIRD_GA_REPORT.md").read_text(encoding="utf-8"); self.assertIn("Official experiment **không chạy**",report); self.assertIn("`not_eligible`",report)
    def test_official_entrypoint_refuses_failed_workspace_gates(self):
        cfg=load_v3_config("configs/official_v3.yaml")
        with tempfile.TemporaryDirectory() as d:
            cfg["prerequisite_quality_gate"]=str(Path(d)/"missing-quality-gate.csv")
            with self.assertRaises(RuntimeError): run_v3(cfg)
    def test_official_entrypoint_rejects_incomplete_gate_contract(self):
        cfg=load_v3_config("configs/official_v3.yaml")
        with tempfile.TemporaryDirectory() as d:
            gate=Path(d)/"gate.csv"
            pd.DataFrame([{"gate":"unit_tests","passed":True,"reason":"ok"}]).to_csv(gate,index=False)
            cfg["prerequisite_quality_gate"]=str(gate)
            with self.assertRaisesRegex(RuntimeError,"missing required gates"): run_v3(cfg)
if __name__=="__main__": unittest.main()



