# V3 Stage 1 clean report

## Outcome

Stage 1 storage and reliability validation passed on 2026-11-18. The bounded
fresh smoke run completed on the real processed SECOM dataset with zero failed
chromosome evaluations.

The generated V3 research quality gate remains `FAIL` by design: this smoke run
contains only A0 and one seed, so it is not an official research run and does
not claim A0-A5/G0-G5 coverage.

## Implemented safeguards

- Preflight checks available disk space before model fitting.
- A shared experiment-wide disk quota covers all fitness, preprocessing, and
  prediction cache layers.
- A free-space reserve stops optional cache writes before the volume is full.
- Cache-capacity events fall back to bounded memory and do not mark a
  chromosome as failed.
- Cache directories are partitioned by seed and outer fold.
- Complete threshold grids are persisted only for the selected GA and Random
  Search winners; threshold selection itself remains inner-OOF.
- Tiny exploratory groups use guarded correlation calculations, avoiding
  misleading NumPy degrees-of-freedom warnings.

## Verification

| Check | Result |
|---|---:|
| Full unit/regression suite | 57/57 passed |
| Fresh smoke failed evaluations | 0 |
| GA unique candidates / inner fits | 5 / 10 |
| Random Search unique candidates / inner fits | 5 / 10 |
| GA optimization time | 69.81 s |
| Random Search optimization time | 58.34 s |
| Baseline total time | 7.40 s |
| Cache disk size | 96.81 MB |
| Configured cache disk cap | 256 MB |
| Cache disk writes skipped | 0 |
| Free disk at preflight | 102,551.47 MB |
| Required free disk at preflight | 1,280 MB |
| Persisted threshold rows | 486 |
| Threshold CSV size | 236,967 bytes |

The 486 threshold rows are exactly two winning chromosomes times 81 thresholds
times three scopes (one pooled inner-OOF curve plus two inner-fold curves).

## Artifacts

- Configuration: `configs/stage1_clean_smoke_v3.json`
- Fresh smoke output: `results/v3/stage1-clean-smoke-20261118/`
- Storage check: `results/v3/stage1-clean-smoke-20261118/storage_preflight.json`
- Budget accounting: `results/v3/stage1-clean-smoke-20261118/candidate_budget_results.csv`
- Runtime accounting: `results/v3/stage1-clean-smoke-20261118/runtime_summary.csv`
- Threshold evidence: `results/v3/stage1-clean-smoke-20261118/threshold_curve.csv`

## Historical storage

The historical `results/v3/official-final-20261031/` directory occupies about
5.36 GB. It was not deleted or modified because it is existing research
evidence. It should be archived or removed only by an explicit retention
decision.

## Gate to Stage 2

Stage 2 mechanics screening may start with a fresh experiment ID and cache
namespace. Its configuration should retain the storage reserve, disk quota,
context partitioning, winner-only threshold persistence, exact candidate
budget, and zero-failure requirement validated here.
