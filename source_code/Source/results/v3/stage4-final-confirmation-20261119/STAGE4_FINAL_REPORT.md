# V3 Stage 4 final nested-CV confirmation

## Outcome

All five outer folds completed. Final project winner: **ga_v3**.
This is a nested-CV project result, not external-dataset validation or a production claim.

## Results

| Method | Mean F2 | F2 std | PR-AUC | Recall | Precision | FP | FN | Logical inner fits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0.1975 | 0.0640 | 0.1489 | 0.2010 | 0.1904 | 18.2 | 16.6 | 0 |
| ga_v3 | 0.3205 | 0.0429 | 0.1669 | 0.6333 | 0.1120 | 107.6 | 7.6 | 1200 |
| random_search | 0.2969 | 0.0288 | 0.1641 | 0.5867 | 0.1034 | 108.0 | 8.6 | 1200 |

## Paired comparisons against Random Search

| method   | reference     |   pairs |   wins |   mean_difference |      ci_low |    ci_high |   effect_size | status    |
|:---------|:--------------|--------:|-------:|------------------:|------------:|-----------:|--------------:|:----------|
| baseline | random_search |       5 |      1 |        -0.0994008 | -0.149729   | -0.0358078 |     -1.39158  | completed |
| ga_v3    | random_search |       5 |      3 |         0.0235432 | -0.00849463 |  0.055581  |      0.574524 | completed |

## Reproducibility and cost

The Stage 2 mechanics and Stage 3 budget decisions were hash-frozen before execution. Search states are checksummed after every chromosome; method/fold results are written as atomic snapshots.
Five outer folds run in three lanes. Private caches prevent reuse across methods. Parallel end-to-end wall-clock is excluded from speed claims; exact logical fits and candidate-compute seconds are retained.

## Interpretation

GA mean F2 is +0.0235 versus matched Random Search and wins 3/5 outer folds. The paired bootstrap interval [-0.0085, +0.0556] includes zero, so this is a project-ranking result rather than a conclusive significance claim. Selection follows the frozen lexicographic rule: F2, PR-AUC, precision, fewer FP, then lower F2 variability.
