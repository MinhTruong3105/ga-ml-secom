# V3 Stage 3 budget-confirmation report

## Outcome

Stage 3 completed all 30 seed/method/budget snapshots with zero failed evaluations.
Use candidate budget **40** for routine development and **80** for the one-time final confirmation.

## Five-seed results

| Budget | Method | Mean F2 | F2 std | PR-AUC | Recall | Precision | Mean FP | Mean FN | Inner fits |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | ga_v3 | 0.3056 | 0.0388 | 0.1844 | 0.6190 | 0.1026 | 117.8 | 8.0 | 300 |
| 20 | random_search | 0.3581 | 0.0572 | 0.1929 | 0.6286 | 0.1333 | 87.0 | 7.8 | 300 |
| 40 | ga_v3 | 0.3221 | 0.0503 | 0.1686 | 0.5524 | 0.1268 | 85.4 | 9.4 | 600 |
| 40 | random_search | 0.3291 | 0.0687 | 0.1681 | 0.5143 | 0.1392 | 68.2 | 10.2 | 600 |
| 80 | ga_v3 | 0.3342 | 0.0439 | 0.1627 | 0.5905 | 0.1250 | 90.0 | 8.6 | 1200 |
| 80 | random_search | 0.3027 | 0.0399 | 0.1649 | 0.5333 | 0.1191 | 86.2 | 9.8 | 1200 |

## Paired interpretation

- Budget 20: GA F2 wins 1/5 seeds; mean paired F2 difference -0.0525.
- Budget 40: GA F2 wins 3/5 seeds; mean paired F2 difference -0.0070.
- Budget 80: GA F2 wins 5/5 seeds; mean paired F2 difference +0.0315.

## Cost decision

Budget 40 retains 96.4% of the confirmation-budget GA F2 while using 600/1200 inner fits across five seeds.
Budget 80 is retained for final evidence because GA wins F2 in 5/5 paired seeds with mean difference +0.0315.
The five contexts are too few for a strong significance claim. Random Search outer F2 also declines as its search budget rises, which is consistent with development-selection overfitting and should be discussed as a limitation.

## Runtime and checkpoint scope

Every chromosome and every seed/method/budget snapshot is atomically checkpointed. Re-running the command skips completed snapshots and extends only missing candidates.
Methods use private in-memory caches. Three seed lanes reduce elapsed time, so parallel end-to-end wall-clock is not used for a speed claim; the report retains candidate-compute seconds and exact inner-fit counts.

## Decision

- Routine experiments and debugging: budget **40**.
- Frozen final GA-versus-Random-Search comparison: budget **80**, run once.
- Do not increase beyond 80 without a new hypothesis: current evidence already shows diminishing GA gains and comparator selection overfitting.
