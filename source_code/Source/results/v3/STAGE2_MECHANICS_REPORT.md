# V3 Stage 2 GA-mechanics report

## Outcome

Stage 2 completed successfully on 2026-11-18. Successive halving evaluated 12
predeclared GA-mechanics variants on three development seeds with exact unique
candidate budgets 20→40→80. All 1,440 logical candidate evaluations completed
without a failed chromosome (4,320 logical inner-fold fits).

The promoted mechanics candidate is:

- population size: 8
- crossover rate: **0.90**
- mutation rate: 0.20
- elite size: 1
- tournament size: 2
- adaptive mutation: disabled
- duplicate control: enabled

This is a development screening decision, not an official claim.

## Protocol

- Development seeds: 42, 43, 44
- One stratified development holdout per seed
- Three inner folds shared by every variant for that seed
- Stage A: 12 variants × budget 20; promote six
- Stage B: 6 variants × budget 40; promote three
- Stage C: 3 variants × budget 80
- Primary ordering: mean F2, mean PR-AUC, lower F2 standard deviation, fewer FP
- Decision threshold: selected from inner-OOF predictions
- Outer holdout: used only for mechanics screening comparison

Candidate-budget checkpoints were extended in place. Moving from 20 to 40
evaluated only 20 additional candidates; moving from 40 to 80 evaluated only 40
additional candidates.

## Stage results

### Budget 20 — top six

| Rank | Variant | Mean F2 | PR-AUC | F2 std | Mean FP |
|---:|---|---:|---:|---:|---:|
| 1 | crossover 0.90 | 0.3259 | 0.1893 | 0.0175 | 112.7 |
| 2 | elite size 2 | 0.3233 | 0.1710 | 0.0326 | 110.7 |
| 3 | duplicate control off | 0.3207 | 0.1819 | 0.0153 | 120.3 |
| 4 | control | 0.3184 | 0.1765 | 0.0165 | 113.0 |
| 5 | crossover 0.60 | 0.3184 | 0.1765 | 0.0165 | 113.0 |
| 6 | mutation 0.30 + crossover 0.90 + tournament 3 | 0.3166 | 0.1639 | 0.0161 | 102.7 |

### Budget 40 — promoted three

| Rank | Variant | Mean F2 | PR-AUC | F2 std | Mean FP |
|---:|---|---:|---:|---:|---:|
| 1 | crossover 0.90 | 0.3226 | 0.1644 | 0.0186 | 98.7 |
| 2 | control | 0.3222 | 0.1734 | 0.0144 | 110.3 |
| 3 | elite size 2 | 0.3194 | 0.1617 | 0.0170 | 112.0 |

Duplicate control off fell to rank 6 at budget 40 (mean F2 0.3082), supporting
retention of global duplicate control.

### Budget 80 — finalists

| Rank | Variant | Mean F2 | PR-AUC | F2 std | Mean FP | Mean FN |
|---:|---|---:|---:|---:|---:|---:|
| 1 | crossover 0.90 | **0.3219** | **0.1471** | 0.0202 | 99.3 | 8.3 |
| 2 | elite size 2 | 0.3122 | 0.1365 | 0.0222 | 95.3 | 9.0 |
| 3 | control | 0.3003 | 0.1447 | 0.0221 | 92.7 | 9.7 |

At budget 80, crossover 0.90 beat the control on F2 in two seeds and tied in
one. The paired mean F2 difference was +0.0217. Mean PR-AUC difference was
+0.0024; crossover 0.90 used 6.7 more FP but reduced FN by 1.3 on average.
Three seeds are insufficient for a significance claim.

## Budget observation

The crossover-0.90 outer F2 trajectory was 0.3259→0.3226→0.3219 for budgets
20→40→80. More search did not improve development outer F2 monotonically.
Therefore Stage 2 selects the mechanics, but does **not** select budget 80 as
the final operating budget. The later budget study should compare 20, 40, and
80 using confirmation contexts and a matched Random Search comparator; budget
20–40 is the current efficiency hypothesis.

## Runtime interpretation

Exact prediction/preprocessing cache reuse was shared among variants within
each seed to reduce wall-clock time. Some runs also resumed checkpoints created
before the cache-assisted restart. Consequently, per-variant runtime and
execution-fit counters are intentionally labelled
`cache_assisted_screening_not_valid_for_speed_claims`. Fresh runtime must be
measured later for the promoted configuration and comparator only.

## Verification

- Stage result: `stage2_pass=true`
- Failed evaluations: 0
- Every Stage A variant: 3 contexts × 20 unique candidates
- Every Stage B variant: 3 contexts × 40 unique candidates
- Every Stage C finalist: 3 contexts × 80 unique candidates
- Full regression suite: 58/58 passed
- Storage preflight: passed

## Artifacts

- Configuration: `configs/stage2_mechanics_screening_v3.json`
- Runner: `src/ga_ml/v3_mechanics.py`
- Promotion decisions: `results/v3/stage2-mechanics-screening-20261118/promotion_decisions.json`
- Stage summary: `results/v3/stage2-mechanics-screening-20261118/stage_summary.csv`
- Per-seed results: `results/v3/stage2-mechanics-screening-20261118/stage_results.csv`
- Evaluation history: `results/v3/stage2-mechanics-screening-20261118/evaluation_history.csv`
- Generation history: `results/v3/stage2-mechanics-screening-20261118/generation_history.csv`

## Decision for the next stage

Carry `crossover_rate=0.90` forward as the primary mechanics candidate. Retain
the original control as the required comparator. Do not carry elite size 2,
adaptive mutation, disabled duplicate control, or the small/deep population
layout into the primary path unless a later failure-driven diagnosis requires
them.
