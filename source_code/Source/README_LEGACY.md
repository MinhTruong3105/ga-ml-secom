# GA-ML — Genetic Algorithm cho pipeline UCI SECOM

Dự án gồm EDA/làm sạch cấu trúc và phiên bản GA đầu tiên tối ưu pipeline Logistic Regression.

Cài dependency:

```powershell
python -m pip install -r requirements.txt
```

## Chạy lại

```powershell
python src/run_eda.py
```

File raw được giữ trong `data/raw/secom_uci/`. Kết quả chính:

- `data/processed/structurally_clean_data.csv`
- `reports/BASELINE_DATA_PREP_SUMMARY.md` — bản tóm tắt dạng bảng để chọn baseline và gene GA
- `reports/EDA_REPORT.md`
- `reports/tables/`
- `reports/figures/`

Dữ liệu structurally clean vẫn giữ giá trị thiếu. Imputation, scaling, xử lý outlier, feature selection, PCA và sampling phải được fit trong training fold ở giai đoạn baseline.

Cột `timestamp` không nằm trong `structurally_clean_data.csv`; nó chỉ được giữ trong dữ liệu raw và các bảng EDA thời gian.

## Chạy phiên bản GA đầu tiên

Development mode (1 outer split phân tầng cho mỗi seed, inner 3-fold):

```powershell
python -m src.run_experiment --config configs/development.json
```

Chạy kiểm thử:

```powershell
python -m unittest discover -s tests -v
```

Full nested cross-validation đã có cấu hình nhưng không tự chạy:

```powershell
python -m src.run_experiment --config configs/full.json
```

Kết quả development được ghi vào `results/`. GA và Random Search dùng cùng số pipeline thực sự được đánh giá trong từng seed/outer fold.

Development run ba seed hiện mất khoảng 48 phút trên máy thử nghiệm. Chưa nên chạy full mode trước khi bổ sung checkpoint và cache preprocessing theo fold, đặc biệt cho correlation filtering.

Tạo lại báo cáo từ các CSV đã lưu mà không chạy lại thí nghiệm:

```powershell
python -m src.rebuild_results_report --results results
```

## Kiến trúc

- `src/ga_ml/data/`: đọc dữ liệu và chia outer/inner folds.
- `src/ga_ml/preprocessing/`: missing filter, median imputation, indicator, correlation filter và pipeline builder.
- `src/ga_ml/models/`: Logistic Regression; có thể thêm model mới mà không sửa logic GA.
- `src/ga_ml/optimization/`: chromosome, fitness, GA, cache và Random Search.
- `src/ga_ml/evaluation/`: metrics, outer evaluation và tạo báo cáo.
- `src/ga_ml/tracking/`: ghi CSV/JSON theo cách tái lập.
- `configs/`: cấu hình development và full; logic thuật toán không hard-code ngân sách.
- `tests/`: unit test và smoke test end-to-end.

## Pipeline V2

V2 giữ nguyên V1 và ghi output riêng. Chạy test và smoke:

```powershell
python -m unittest discover -s tests -v
python -m src.run_experiment_v2 --config configs/smoke_v2.yaml
```

Development protocol năm seed nằm ở `configs/experiment_protocol_v2.yaml`. Cấu hình official 5×3, 10 seed đã chuẩn bị tại `configs/official_v2.yaml` nhưng không tự động chạy. Benchmark công bằng B0/B1/B2:

```powershell
python -m src.run_v2_benchmark --config configs/development_v2_no_ablation.yaml
```

Báo cáo chính: `results/v2/SECOND_GA_REPORT.md`. Ablation A1–A5 chưa chạy đầy đủ và được ghi rõ trong báo cáo; không chạy official trước khi hoàn tất bước này.

## Pipeline V3

V3 bổ sung checkpoint/resume cho GA jobs, cache hybrid chia sẻ giữa ablation, protocol fixed-candidate/fixed-model-fit, quality gates và baseline scorecard.

```powershell
python -m unittest discover -s tests -v
python -m src.run_experiment_v3 --config configs/experiment_protocol_v3.yaml
python -m src.run_v3_benchmark --config configs/experiment_protocol_v3.yaml
```

### V3 improvement-loop status

The legacy project registry is `results/v3/experiment_registry.json`. Historical
`official` artifacts are preserved, but an incomplete ablation gate invalidates them
as an official research baseline. Rebuild the measurement audit with:

```powershell
python -m src.run_v3_round_audit `
  --development-output results/v3/development `
  --screening-output results/v3/rounds/round1-screening-20261029
```

The authoritative cross-series handoff state is generated without fitting models and lives in
`results/v3/global_registry/`. It merges `rounds/` and `iterations/`, validates global
A0-A5/G0-G5 coverage, and distinguishes canonical, historical, pending, and invalidated
evidence:

```powershell
python -m src.run_v3_global_registry
```

Each new round uses a new `experiment_id`, cache namespace, checkpoint identity, and
`round_decision.json`. Runtime comparisons are valid only when
`runtime_measurement_scope=fresh_run`; resumed/cache-rebuild timings are excluded from
the scorecard. Full inner-OOF threshold grids are written to `threshold_curve.csv`.

Round 3 adds an optional exact `unique_candidate_budget` for GA mechanics studies.
Duplicate control tracks canonical chromosome keys across the full trajectory and
falls back to deterministic random resampling when mutation cannot create novelty.
The P3×G4 layout was stopped after a paired two-seed test; P4×G3 with adaptive
mutation disabled remains the development mechanics candidate. See
`results/v3/rounds/round3-mechanics-decision-20261029/round_decision.json`.

V3 chính thức dùng ba phương pháp lõi: baseline Logistic Regression cố định, GA và Random Search. GA và Random Search được so sánh theo cùng số candidate duy nhất trên cùng inner folds. Các ablation được xác nhận trong smoke; development năm seed chỉ chạy bộ lõi để đo độ ổn định trước official.

Chạy smoke sau cùng (một seed, chỉ xác nhận kỹ thuật):

```powershell
python -m src.run_experiment_v3 --config configs/experiment_protocol_v3.yaml
```

Kết quả được ghi tại `results/v3/smoke-final/`. Smoke phải hoàn tất nhưng cố ý không đủ điều kiện official vì chưa có năm seed.

Chạy development gate năm seed:

```powershell
python -m src.run_experiment_v3 --config configs/development_v3.yaml
```

Chỉ sau khi `results/v3/development/quality_gate_summary.csv` PASS mới chạy:

```powershell
python -m src.run_experiment_v3 --config configs/official_v3.yaml
```

Official dùng nested stratified 5-fold, năm seed và chỉ chạy A0 cùng Protocol C lõi. Cache schema v4 đưa inner split, model, fitness và class-weight mode vào identity để tránh tái sử dụng cache sai cấu hình.

### Stage 1 clean smoke (storage and reliability)

The bounded V3 smoke configuration is `configs/stage1_clean_smoke_v3.json`:

```powershell
python -m unittest discover -s tests -v
python -m src.run_experiment_v3 --config configs/stage1_clean_smoke_v3.json
```

This configuration reserves 1 GB of free disk space, caps the experiment cache
at 256 MB, partitions cache paths by seed/outer fold, and persists complete
threshold curves only for the winning GA and Random Search chromosomes. Cache
quota exhaustion skips optional disk persistence without converting a valid
model evaluation into a failed chromosome. See
`results/v3/STAGE1_CLEAN_REPORT.md` for the validated fresh-run measurements.

### Stage 2 GA-mechanics screening

The successive-halving mechanics study is reproducible with:

```powershell
python -m src.run_v3_mechanics --config configs/stage2_mechanics_screening_v3.json
```

It evaluates 12 predeclared mechanics variants on seeds 42–44 at candidate
budgets 20, 40, and 80, promoting 12→6→3 variants. Checkpoints extend the
candidate budget without evaluating earlier chromosomes again. Exact-key cache
reuse is shared within each seed to reduce screening cost, so screening runtime
is explicitly excluded from speed claims. See
`results/v3/STAGE2_MECHANICS_REPORT.md` for the decision and limitations.

### Stage 3 budget confirmation

The checkpointed five-seed GA-versus-Random-Search budget study is reproducible with:

```powershell
python -m src.run_v3_budget_confirmation --config configs/stage3_budget_confirmation_v3.json
```

It evaluates matched candidate trajectories 20→40→80 without reevaluating earlier
candidates. Checkpoints are atomic per chromosome and per seed/method/budget snapshot;
the same command safely resumes missing work. Three seed lanes reduce elapsed time,
while private method caches prevent cross-method runtime reuse. The decision is budget
40 for routine development and budget 80 for the one-time frozen confirmation. See
`results/v3/stage3-budget-confirmation-20261118/STAGE3_BUDGET_REPORT.md`.

### Stage 4 final nested-CV confirmation

The frozen final project comparison is reproducible and resumable with:

```powershell
python -m src.run_v3_final_confirmation --config configs/stage4_final_confirmation_v3.json
```

It validates the Stage 2 mechanics and Stage 3 budget hashes before running five
outer folds. Each fold contains the fixed reference baseline, GA, and matched-budget
Random Search. The run uses atomic chromosome checkpoints, fold/method snapshots,
private caches, and winner-only threshold curves. GA is the final project winner by
the frozen ranking rule; the paired confidence interval still includes zero, so this
is not presented as external validation or a conclusive significance claim. See
`results/v3/stage4-final-confirmation-20261119/STAGE4_FINAL_REPORT.md`.

### Stage 5 post-hoc analysis

Generate all report tables and figures without fitting a model:

```powershell
python -m src.run_v3_stage5_analysis --config configs/stage5_analysis_v3.json
```

This stage validates all ten final search checkpoints, analyzes 4,701 outer
predictions, and creates seven figures covering budget efficiency, final metrics,
fold stability, FP/FN trade-offs, convergence, thresholds/features, and error
overlap. Its manifest explicitly records `new_model_fits=0`. See
`results/v3/stage5-analysis-20261119/STAGE5_ANALYSIS_REPORT.md`.
