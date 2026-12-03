# THIRD GA REPORT — Pipeline V3

## Kết luận điều hành

V3 mode `smoke` hoàn tất trong 331.3s. Quality gate: **FAIL**. Official experiment **không chạy**.

V1/V2 được bảo toàn bằng SHA-256. Checkpoint/resume, corruption detection, shared cache và hai kiểu budget đã được cài đặt. Vì development A0–A5/G0–G5 năm seed chưa chạy, nhãn V3 là `not_eligible`; scorecard chỉ là development/smoke evidence, không phải official baseline.

## Phương pháp chính

| method           |   runs |   f2_mean |   pr_auc_mean |   recall_mean |   precision_mean |   fp_mean |   fn_mean |
|:-----------------|-------:|----------:|--------------:|--------------:|-----------------:|----------:|----------:|
| baseline         |      1 |  0.128205 |      0.118627 |      0.142857 |        0.0909091 |        30 |        18 |
| ga_v1_compatible |      1 |  0.215517 |      0.131518 |      0.238095 |        0.15625   |        27 |        16 |
| ga_v2a           |      1 |  0.193798 |      0.125218 |      0.238095 |        0.111111  |        40 |        16 |
| ga_v2b           |      1 |  0.300633 |      0.144612 |      0.904762 |        0.0818966 |       213 |         2 |
| ga_v3            |      1 |  0.300633 |      0.144612 |      0.904762 |        0.0818966 |       213 |         2 |
| random_search    |      1 |  0.310078 |      0.160521 |      0.761905 |        0.091954  |       158 |         5 |

## A1–A5

| ablation   |       f2 |   pr_auc |   recall |   precision |   fp |   fn |   actual_model_fits |   runtime_seconds | status    |
|:-----------|---------:|---------:|---------:|------------:|-----:|-----:|--------------------:|------------------:|:----------|
| A0         | 0.128205 | 0.118627 | 0.142857 |   0.0909091 |   30 |   18 |                   1 |           8.93826 | completed |
| A1         | 0.276074 | 0.105505 | 0.428571 |   0.113924  |   70 |   12 |                  10 |           8.17005 | completed |
| A2         | 0.310734 | 0.11372  | 0.52381  |   0.11828   |   82 |   10 |                  12 |           6.86838 | completed |
| A3         | 0.172414 | 0.11372  | 0.190476 |   0.125     |   28 |   17 |                   0 |           1.66495 | completed |
| A4         | 0.193798 | 0.125218 | 0.238095 |   0.111111  |   40 |   16 |                  12 |          35.8137  | completed |
| A5         | 0.300633 | 0.144612 | 0.904762 |   0.0818966 |  213 |    2 |                   2 |          23.0667  | completed |
| V1C        | 0.215517 | 0.131518 | 0.238095 |   0.15625   |   27 |   16 |                  14 |          41.9756  | completed |

## G0–G5

| ablation   |       f2 |   pr_auc |   recall |   precision |   actual_model_fits |   runtime_seconds |   diversity |   mutation_rate | status    |
|:-----------|---------:|---------:|---------:|------------:|--------------------:|------------------:|------------:|----------------:|:----------|
| G0         | 0.339367 | 0.141272 | 0.714286 |   0.109489  |                   6 |          24.3649  |           1 |            0.2  | completed |
| G1         | 0.300633 | 0.144612 | 0.904762 |   0.0818966 |                   0 |           1.55477 |           1 |            0.19 | completed |
| G2         | 0.300633 | 0.144612 | 0.904762 |   0.0818966 |                   0 |           1.54744 |           1 |            0.19 | completed |
| G3         | 0.300633 | 0.144612 | 0.904762 |   0.0818966 |                  12 |          43.2056  |           1 |            0.19 | completed |
| G4         | 0.300633 | 0.144612 | 0.904762 |   0.0818966 |                   0 |           1.56318 |           1 |            0.19 | completed |
| G5         | 0.300633 | 0.144612 | 0.904762 |   0.0818966 |                   0 |           1.58912 |           1 |            0.19 | completed |

Các kết quả trên chỉ là smoke một seed; không được dùng để kết luận causal hoặc chọn baseline chính thức.

## Checkpoint, cache và parallel

Checkpoint atomic lưu chromosome, generation, population index, RNG state, config/split hash. Interruption A1 được resume; unit test xác nhận kết quả trùng uninterrupted và không đánh giá lại chromosome đã hoàn tất.

Cache hybrid dùng key chứa dataset/fold/index/config/version/schema/seed, LRU memory, atomic disk write và checksum. Cross-ablation reuse chỉ xảy ra với exact key. Cache corruption bị phát hiện và raise lỗi.

Trong A1–A5/G0–G5/V1-compatible, 146 logical inner fits sẽ cần nếu không chia sẻ; thực tế chạy 68 fits, tránh 78 fits (53.4%). Cache peak memory khoảng 77.4 MB, disk khoảng 77.9 MB; lookup/write overhead lần lượt khoảng 0.004s/2.30s.

Parallel completion-order equivalence đã pass test. Benchmark 8 chromosome cho B0/B1/B2 đạt 13.52s/8.04s/4.93s; B2 n_jobs=2 nhanh 2.74× so với B0, giảm fits 16 xuống 8 và giữ nguyên metric/best chromosome. Peak Python memory tăng từ 19.3 MB lên khoảng 50.2 MB.

## Protocol C và F

| protocol   | method        |   candidate_budget |   unique_candidates |   actual_model_fits |       f2 |   pr_auc |
|:-----------|:--------------|-------------------:|--------------------:|--------------------:|---------:|---------:|
| C          | ga_v3         |                  6 |                   6 |                  12 | 0.300633 | 0.144612 |
| C          | random_search |                  6 |                   6 |                  12 | 0.310078 | 0.160521 |

| protocol   | method        |   model_fit_budget |   actual_model_fits |       f2 |   pr_auc |
|:-----------|:--------------|-------------------:|--------------------:|---------:|---------:|
| F          | ga_v3         |                 12 |                  12 | 0.300633 | 0.144612 |
| F          | random_search |                 12 |                  12 | 0.263158 | 0.126976 |

Một seed smoke không đủ để nói GA vượt Random Search theo bất kỳ budget protocol nào.

## Threshold, convergence và gene

V3-B dùng inner OOF threshold và không dùng outer-test. Selected threshold/gap được lưu; toàn bộ threshold curve chưa persistence nên gate phân tích threshold vẫn chưa hoàn chỉnh.
Có 5 convergence warnings và 0 evaluation failure trong smoke đã hoàn tất. Gene tables gồm top 5/10/20%; các correlation chỉ là association.

## Precision–recall và lỗi vận hành

`confusion_matrix_details.csv` báo FP/FN và số FP tăng thêm cho mỗi FN giảm được so với baseline. F2 không được diễn giải tách khỏi chi phí false positive.

## Quality gate

| gate                            | passed   | reason                                               |
|:--------------------------------|:---------|:-----------------------------------------------------|
| unit_tests                      | True     | Validated separately; final suite must remain green  |
| smoke_all_ablations             | True     | A0-A5 and G0-G5 smoke completed                      |
| resume_validation               | True     | Unit and live interruption validation                |
| random_search_checkpoint_resume | False    | Random Search resume is not yet implemented           |
| threshold_curve_persistence     | False    | Selected thresholds saved; full curves not persisted |
| sequential_parallel_equivalence | True     | V2/V3 regression test n_jobs=1 vs 2                  |
| leakage_tests                   | True     | Fold-scoped keys and outer-test exclusion tests pass |
| split_reuse_tests               | True     | All compared methods use the same persisted inner split hash |
| output_versioning_no_overwrite  | True     | V3 writes only under results/v3; V1/V2 hashes unchanged |
| cache_corruption_key_tests      | True     | Checksum, mismatch and LRU tests pass                |
| development_five_seeds          | False    | Not completed in smoke run                           |
| A0_A5_development               | False    | Five-seed ablation not run                           |
| G0_G5_development               | False    | Five-seed component ablation not run                 |
| resource_benchmark              | True     | 8-chromosome B0/B1/B2 benchmark completed            |
| v1_v2_preserved                 | True     | SHA-256 verified                                     |
| candidate_config_frozen         | False    | Cannot freeze before development gates               |

## Baseline selection

| method           |   mean_f2 |   mean_pr_auc |   mean_recall |   mean_precision |   mean_fp |   mean_fn | quality_gate_pass   | eligible_as_baseline   | baseline_label                 | selection_reason                        |
|:-----------------|----------:|--------------:|--------------:|-----------------:|----------:|----------:|:--------------------|:-----------------------|:-------------------------------|:----------------------------------------|
| baseline         |  0.128205 |      0.118627 |      0.142857 |        0.0909091 |        30 |        18 | False               | False                  | development_baseline_candidate | lower_predeclared_lexicographic_score   |
| ga_v2a           |  0.193798 |      0.125218 |      0.238095 |        0.111111  |        40 |        16 | False               | False                  | development_baseline_candidate | lower_predeclared_lexicographic_score   |
| ga_v2b           |  0.300633 |      0.144612 |      0.904762 |        0.0818966 |       213 |         2 | False               | False                  | development_baseline_candidate | lower_predeclared_lexicographic_score   |
| ga_v3            |  0.300633 |      0.144612 |      0.904762 |        0.0818966 |       213 |         2 | False               | False                  | development_baseline_candidate | lower_predeclared_lexicographic_score   |
| ga_v1_compatible |  0.215517 |      0.131518 |      0.238095 |        0.15625   |        27 |        16 | False               | False                  | development_baseline_candidate | lower_predeclared_lexicographic_score   |
| random_search    |  0.310078 |      0.160521 |      0.761905 |        0.091954  |       158 |         5 | False               | False                  | development_baseline_candidate | highest_predeclared_lexicographic_score |

Không cấu hình nào được gắn `official_baseline_v3`. Candidate có điểm smoke cao nhất không được coi là baseline vì gate development/official chưa đạt.

## Chi phí official và giới hạn

Một method official có trần 22,500 inner fits (~21.9 CPU giờ theo profiling V2). Năm method khoảng 109.4 CPU giờ trước cache/preprocessing/outer fits.

Random Search chưa có checkpoint/resume và threshold curve đầy đủ chưa được persistence; đây là hai gate fail được công bố. V4 nên hoàn tất hai phần này và chạy ablation chia job năm seed trước khi cân nhắc model/feature engineering mới.



