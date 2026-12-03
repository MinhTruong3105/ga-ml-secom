from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .optimization.chromosome import Chromosome, crossover, mutate, random_chromosome
from .optimization.genetic_algorithm import population_diversity
from .v2_engine import V2FitnessEvaluator, V2FitnessResult
from .v3_checkpoint import CheckpointIdentity, CheckpointStore, canonical_json


@dataclass
class V3SearchResult:
    best_result: V2FitnessResult
    best_generation: int
    evaluation_history: pd.DataFrame
    generation_history: pd.DataFrame
    final_population: list[Chromosome]
    stopped_generation: int
    stop_reason: str
    resumed: bool
    checkpoint_path: Path
    evaluated_new: int
    reused_from_checkpoint: int


def result_from_record(row: dict[str, Any]) -> V2FitnessResult:
    chromosome=Chromosome.from_dict(row)
    metrics={k:float(row[k]) for k in ["mean_f2","mean_pr_auc","mean_recall","mean_precision","mean_f1","mean_balanced_accuracy","mean_roc_auc"] if k in row and row[k] is not None}
    return V2FitnessResult(str(row["chromosome_id"]),chromosome,float(row["fitness"]),metrics,float(row["decision_threshold"]),float(row.get("mean_feature_count",np.nan)),float(row.get("evaluation_seconds",0.0)),str(row.get("status","success_converged")),str(row.get("error_message","")),int(row.get("convergence_warning_count",0)),bool(row.get("cache_hit",False)))


def _chromosome_dict(chromosome: Chromosome) -> dict[str,Any]: return dict(chromosome.__dict__)
def _key(chromosome: Chromosome) -> str: return canonical_json(chromosome.normalized_key())
def _now() -> str: return datetime.now(timezone.utc).isoformat()


def _unique_candidate(candidate, seen, rng, space, rate, attempts, locked, enabled=True):
    if not enabled:
        return candidate
    tries=0
    while canonical_json(candidate.normalized_key()) in seen and tries<attempts:
        candidate=mutate(candidate,rng,space,max(rate,.5))
        if locked: candidate=Chromosome(**{**candidate.__dict__,**locked})
        tries+=1
    # Mutation can oscillate among previously evaluated values, especially with
    # a small population. Fall back to deterministic RNG sampling so an exact
    # unique-candidate budget is either satisfied or fails explicitly.
    fallback_tries=0
    while canonical_json(candidate.normalized_key()) in seen and fallback_tries<max(100,attempts*10):
        candidate=random_chromosome(rng,space)
        if locked: candidate=Chromosome(**{**candidate.__dict__,**locked})
        fallback_tries+=1
    if canonical_json(candidate.normalized_key()) in seen:
        raise RuntimeError("Unable to generate a globally unique chromosome within the resampling limit")
    return candidate


def run_ga_v3_checkpointed(evaluator: V2FitnessEvaluator, space: dict[str,Any], ga: dict[str,Any], seed:int,
    early:dict[str,Any], adaptive:dict[str,Any], duplicates:dict[str,Any], checkpoint_store:CheckpointStore,
    identity:CheckpointIdentity, config_hash:str, split_hash:str, locked:dict[str,Any]|None=None,
    interrupt_after:int|None=None, resume:bool=True, allow_budget_extension:bool=False) -> V3SearchResult:
    locked=locked or {}; state=checkpoint_store.load(identity,config_hash,split_hash) if resume else None; resumed=state is not None
    unique_budget=int(ga["unique_candidate_budget"]) if ga.get("unique_candidate_budget") is not None else None
    if state is not None and state["status"]=="completed":
        completed_unique=len(state.get("completed_by_key",{}))
        can_extend=bool(allow_budget_extension and unique_budget is not None and unique_budget>completed_unique)
        if can_extend:
            state["status"]="running"; state["stop_reason"]=""; state["stopped_generation"]=-1; state["updated_at_utc"]=_now(); checkpoint_store.save(identity,state)
        else:
            best=result_from_record(state["global_best_record"])
            return V3SearchResult(best,int(state["best_generation"]),pd.DataFrame(state["evaluation_rows"]),pd.DataFrame(state["generation_rows"]),[Chromosome.from_dict(x) for x in state["population"]],int(state["stopped_generation"]),state["stop_reason"],True,checkpoint_store.state_path(identity),0,int(state.get("reused_from_checkpoint",0)))
    if state is None:
        rng=np.random.default_rng(seed); size=int(ga["population_size"]); population=[]; seen=set()
        while len(population)<size:
            c=random_chromosome(rng,space)
            if locked: c=Chromosome(**{**c.__dict__,**locked})
            c=_unique_candidate(c,seen,rng,space,float(ga["mutation_rate"]),int(duplicates.get("max_resample_attempts",20)),locked,bool(duplicates.get("enabled",True)))
            population.append(c); seen.add(_key(c))
        mutation=float(adaptive.get("initial_rate",ga["mutation_rate"])) if adaptive.get("enabled") else float(ga["mutation_rate"])
        state={"status":"pending","config_hash":config_hash,"split_hash":split_hash,"generation":0,"population_index":0,"population":[_chromosome_dict(c) for c in population],"current_results":[],"completed_by_key":{},"evaluation_rows":[],"generation_rows":[],"global_best_record":None,"best_generation":0,"stagnant":0,"mutation_rate":mutation,"rng_state":rng.bit_generator.state,"last_chromosome_id":"","stop_reason":"","stopped_generation":-1,"reused_from_checkpoint":0,"updated_at_utc":_now()}
        checkpoint_store.save(identity,state)
    else:
        rng=np.random.default_rng(); rng.bit_generator.state=state["rng_state"]
    state["status"]="running"; checkpoint_store.save(identity,state)
    evaluated_new=0; reused=0; generations=int(ga["generations"]); size=int(ga["population_size"])
    if unique_budget is not None and unique_budget < size:
        raise ValueError("unique_candidate_budget must be at least population_size")
    try:
        while int(state["generation"])<generations:
            generation=int(state["generation"]); population=[Chromosome.from_dict(x) for x in state["population"]]; results=[result_from_record(x) for x in state["current_results"]]
            budget_stop=False
            for index in range(len(results),len(population)):
                chromosome=population[index]; key=_key(chromosome)
                if key in state["completed_by_key"]:
                    row=dict(state["completed_by_key"][key]); row["cache_hit"]=True; row["evaluation_seconds"]=0.0; result=result_from_record(row); reused+=1
                else:
                    result=evaluator.evaluate(chromosome); evaluated_new+=1; state["completed_by_key"][key]=result.to_record()
                results.append(result); row={"generation":generation,"population_index":index,**result.to_record()}; state["evaluation_rows"].append(row); state["current_results"].append(result.to_record()); state["population_index"]=index; state["last_chromosome_id"]=result.chromosome_id; state["rng_state"]=rng.bit_generator.state; state["updated_at_utc"]=_now(); checkpoint_store.save(identity,state)
                if interrupt_after is not None and evaluated_new>=interrupt_after:
                    state["status"]="interrupted"; state["updated_at_utc"]=_now(); checkpoint_store.save(identity,state); raise InterruptedError("Simulated interruption after atomic chromosome checkpoint")
                if unique_budget is not None and len(state["completed_by_key"])>=unique_budget:
                    best_row=max(state["evaluation_rows"],key=lambda x:(float(x["fitness"]),str(x["chromosome_id"])))
                    state["global_best_record"]={k:v for k,v in best_row.items() if k not in {"generation","population_index"}}
                    state["best_generation"]=int(best_row["generation"])
                    state["status"]="completed"; state["stopped_generation"]=generation; state["stop_reason"]="unique_candidate_budget"; state["reused_from_checkpoint"]=int(state.get("reused_from_checkpoint",0))+reused; state["updated_at_utc"]=_now(); checkpoint_store.save(identity,state)
                    budget_stop=True
                    break
            if budget_stop:
                break
            ranked=sorted(zip(population,results),key=lambda x:(-x[1].fitness,x[1].chromosome_id)); current=ranked[0][1]; delta=float(early.get("min_delta",.001))
            global_best=result_from_record(state["global_best_record"]) if state["global_best_record"] else None
            if global_best is None or current.fitness>global_best.fitness+delta:
                global_best=current; state["global_best_record"]=current.to_record(); state["best_generation"]=generation; state["stagnant"]=0
            else: state["stagnant"]=int(state["stagnant"])+1
            unique_count,unique_ratio,distance=population_diversity(population,space); fitness=np.asarray([r.fitness for r in results])
            state["generation_rows"].append({"generation":generation,"best_fitness":float(fitness.max()),"mean_fitness":float(fitness.mean()),"median_fitness":float(np.median(fitness)),"std_fitness":float(fitness.std()),"worst_fitness":float(fitness.min()),"number_unique_chromosomes":unique_count,"population_diversity_unique_ratio":unique_ratio,"population_mean_normalized_gene_distance":distance,"duplicate_count":size-unique_count,"mutation_rate":float(state["mutation_rate"]),"best_chromosome_id":current.chromosome_id})
            should_stop=generation==generations-1 or (early.get("enabled") and int(state["stagnant"])>=int(early.get("patience",4)))
            if should_stop:
                state["status"]="completed"; state["stopped_generation"]=generation; state["stop_reason"]="early_stopping" if generation<generations-1 else "max_generations"; state["reused_from_checkpoint"]=int(state.get("reused_from_checkpoint",0))+reused; state["updated_at_utc"]=_now(); checkpoint_store.save(identity,state); break
            mutation_rate=float(state["mutation_rate"])
            if adaptive.get("enabled"):
                if unique_ratio<float(adaptive.get("diversity_threshold",.5)) or int(state["stagnant"])>=int(adaptive.get("stagnation_generations",2)): mutation_rate=min(float(adaptive.get("max_rate",.5)),mutation_rate*1.25)
                else: mutation_rate=max(float(adaptive.get("min_rate",.1)),mutation_rate*.9)
            children=[x[0] for x in ranked[:int(ga["elite_size"])]]
            # Novelty is global to the search trajectory, not merely local to the
            # next generation. This lets an exact unique-candidate budget remain
            # achievable even for small populations and several generations.
            seen=set(state["completed_by_key"])
            seen.update(_key(c) for c in children)
            while len(children)<size:
                ids=rng.integers(0,size,size=int(ga["tournament_size"])); pa=population[max(ids,key=lambda i:results[int(i)].fitness)]
                ids=rng.integers(0,size,size=int(ga["tournament_size"])); pb=population[max(ids,key=lambda i:results[int(i)].fitness)]
                ca,cb=crossover(pa,pb,rng,space) if rng.random()<float(ga["crossover_rate"]) else (pa,pb)
                for child in (ca,cb):
                    child=mutate(child,rng,space,mutation_rate)
                    if locked: child=Chromosome(**{**child.__dict__,**locked})
                    child=_unique_candidate(child,seen,rng,space,mutation_rate,int(duplicates.get("max_resample_attempts",20)),locked,bool(duplicates.get("enabled",True)))
                    children.append(child); seen.add(_key(child))
                    if len(children)==size: break
            state["generation"]=generation+1; state["population_index"]=0; state["population"]=[_chromosome_dict(c) for c in children]; state["current_results"]=[]; state["mutation_rate"]=mutation_rate; state["rng_state"]=rng.bit_generator.state; state["updated_at_utc"]=_now(); checkpoint_store.save(identity,state)
    except InterruptedError: raise
    except Exception:
        state["status"]="failed"; state["updated_at_utc"]=_now(); checkpoint_store.save(identity,state); raise
    best=result_from_record(state["global_best_record"])
    return V3SearchResult(best,int(state["best_generation"]),pd.DataFrame(state["evaluation_rows"]),pd.DataFrame(state["generation_rows"]),[Chromosome.from_dict(x) for x in state["population"]],int(state["stopped_generation"]),state["stop_reason"],resumed,checkpoint_store.state_path(identity),evaluated_new,reused)


def run_random_v3_checkpointed(evaluator: V2FitnessEvaluator, space: dict[str,Any], budget:int, seed:int,
    checkpoint_store:CheckpointStore, identity:CheckpointIdentity, config_hash:str, split_hash:str,
    locked:dict[str,Any]|None=None, interrupt_after:int|None=None, resume:bool=True,
    allow_budget_extension:bool=False) -> V3SearchResult:
    """Checkpointed Random Search with the same unique-candidate contract as GA."""
    if budget <= 0:
        raise ValueError("budget must be positive")
    locked=locked or {}; state=checkpoint_store.load(identity,config_hash,split_hash) if resume else None; resumed=state is not None
    if state is not None and state["status"]=="completed":
        completed_unique=len(state.get("seen_keys",[]))
        can_extend=bool(allow_budget_extension and budget>completed_unique)
        if can_extend:
            state["status"]="running"; state["budget"]=int(budget); state["updated_at_utc"]=_now(); checkpoint_store.save(identity,state)
        else:
            if budget != int(state.get("budget",budget)):
                raise ValueError("Random Search checkpoint budget mismatch")
            best=result_from_record(state["global_best_record"])
            return V3SearchResult(best,-1,pd.DataFrame(state["evaluation_rows"]),pd.DataFrame(),[],-1,"fixed_unique_candidate_budget",True,checkpoint_store.state_path(identity),0,int(state.get("reused_from_checkpoint",0)))
    if state is None:
        rng=np.random.default_rng(seed)
        state={"status":"pending","config_hash":config_hash,"split_hash":split_hash,"budget":int(budget),"attempts":0,"seen_keys":[],"evaluation_rows":[],"global_best_record":None,"rng_state":rng.bit_generator.state,"last_chromosome_id":"","generation":-1,"population_index":-1,"updated_at_utc":_now(),"reused_from_checkpoint":0}
        checkpoint_store.save(identity,state)
    else:
        previous_budget=int(state.get("budget",budget))
        if previous_budget != int(budget):
            if allow_budget_extension and budget>previous_budget:
                state["budget"]=int(budget); checkpoint_store.save(identity,state)
            else:
                raise ValueError("Random Search checkpoint budget mismatch")
        rng=np.random.default_rng(); rng.bit_generator.state=state["rng_state"]
    state["status"]="running"; checkpoint_store.save(identity,state)
    seen=set(state["seen_keys"]); evaluated_new=0
    try:
        while len(seen)<budget:
            state["attempts"]=int(state["attempts"])+1
            if int(state["attempts"])>budget*1000:
                raise RuntimeError("Random Search could not satisfy unique-candidate budget")
            chromosome=random_chromosome(rng,space)
            if locked: chromosome=Chromosome(**{**chromosome.__dict__,**locked})
            key=_key(chromosome)
            if key in seen:
                state["rng_state"]=rng.bit_generator.state
                continue
            result=evaluator.evaluate(chromosome); evaluated_new+=1; seen.add(key)
            row={"generation":-1,"population_index":len(seen)-1,**result.to_record()}
            state["seen_keys"]=sorted(seen); state["evaluation_rows"].append(row); state["last_chromosome_id"]=result.chromosome_id
            current=result_from_record(state["global_best_record"]) if state["global_best_record"] else None
            if current is None or result.fitness>current.fitness: state["global_best_record"]=result.to_record()
            state["population_index"]=len(seen)-1; state["rng_state"]=rng.bit_generator.state; state["updated_at_utc"]=_now(); checkpoint_store.save(identity,state)
            if interrupt_after is not None and evaluated_new>=interrupt_after:
                state["status"]="interrupted"; state["updated_at_utc"]=_now(); checkpoint_store.save(identity,state); raise InterruptedError("Simulated Random Search interruption")
        state["status"]="completed"; state["updated_at_utc"]=_now(); checkpoint_store.save(identity,state)
    except InterruptedError: raise
    except Exception:
        state["status"]="failed"; state["updated_at_utc"]=_now(); checkpoint_store.save(identity,state); raise
    best=result_from_record(state["global_best_record"])
    return V3SearchResult(best,-1,pd.DataFrame(state["evaluation_rows"]),pd.DataFrame(),[],-1,"fixed_unique_candidate_budget",resumed,checkpoint_store.state_path(identity),evaluated_new,0)
