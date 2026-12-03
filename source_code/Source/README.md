# GA-ML — nguồn hoàn chỉnh cuối cùng

Phiên bản đóng gói: 2026-11-19

Đây là mã nguồn cuối của đồ án ứng dụng Genetic Algorithm (GA) để tìm tham số
cho pipeline học máy trên bộ dữ liệu UCI SECOM. Random Search được dùng làm
đối chứng với cùng ngân sách đánh giá; Logistic Regression cố định là baseline.

## 1. Nội dung gói

- `src/ga_ml/`: mã nguồn pipeline, GA, Random Search, checkpoint/cache và phân tích.
- `src/run_v3_*.py`: các chương trình chạy từng giai đoạn.
- `configs/`: toàn bộ cấu hình; cấu hình Stage 1–5 là luồng cuối của đồ án.
- `tests/`: kiểm thử tự động (61/61 đạt tại thời điểm đóng gói).
- `data/processed/`: dữ liệu đã xử lý dùng trong thí nghiệm.
- `results/v3/`: kết quả, checkpoint, bảng và hình chính thức Stage 2–5.
- `requirements.txt`: phiên bản thư viện đã khóa.
- `MANIFEST_SHA256.csv`: checksum từng tệp trong gói.

## 2. Cài đặt

Yêu cầu Python 3.11 trở lên. Tại thư mục gốc của gói:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 3. Kiểm tra source

```powershell
python -m unittest discover -s tests -v
```

Kết quả mong đợi: 61 kiểm thử đạt.

## 4. Luồng chạy cuối

Các lệnh được chạy từ thư mục gốc. Stage 4 là bước tốn tài nguyên nhất; không
cần chạy lại nếu chỉ viết báo cáo vì kết quả chính thức đã có trong `results/`.

```powershell
# Stage 1 — kiểm tra pipeline sạch
python -m src.run_experiment_v3 --config configs/stage1_clean_smoke_v3.json

# Stage 2 — chọn cơ chế GA
python -m src.run_v3_mechanics --config configs/stage2_mechanics_screening_v3.json

# Stage 3 — xác nhận ngân sách
python -m src.run_v3_budget_confirmation --config configs/stage3_budget_confirmation_v3.json

# Stage 4 — xác nhận cuối bằng nested cross-validation
python -m src.run_v3_final_confirmation --config configs/stage4_final_confirmation_v3.json

# Stage 5 — phân tích hậu nghiệm, không fit mô hình mới
python -m src.run_v3_stage5_analysis --config configs/stage5_analysis_v3.json
```

Các cấu hình ghi rõ đường dẫn output. Muốn chạy mới mà không ghi đè kết quả đã
đóng băng, hãy sao chép cấu hình và đổi `experiment_id`, `output_directory` và
`checkpoint_directory`.

## 5. Kết quả chính thức

| Phương pháp | F2 | PR-AUC | Recall | Precision | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.1975 | 0.1489 | 0.2010 | 0.1904 | 18.2 | 16.6 |
| GA | 0.3205 | 0.1669 | 0.6333 | 0.1120 | 107.6 | 7.6 |
| Random Search | 0.2969 | 0.1641 | 0.5867 | 0.1034 | 108.0 | 8.6 |

GA thắng Random Search ở 3/5 fold. Khoảng tin cậy bootstrap của chênh lệch F2
vẫn chứa 0, nên kết luận phù hợp là GA tốt hơn trong thí nghiệm này nhưng chưa
đủ bằng chứng để khẳng định ưu thế thống kê tổng quát.

Các tệp kết quả quan trọng:

- `results/v3/stage4-final-confirmation-20261119/comparison_summary.csv`
- `results/v3/stage4-final-confirmation-20261119/outer_results.csv`
- `results/v3/stage4-final-confirmation-20261119/paired_comparisons.csv`
- `results/v3/stage5-analysis-20261119/figures/`
- `results/v3/STAGE6_REPORT_RESOURCE_CATALOG.md`

## 6. Lưu ý tái lập

- Seed, fold, không gian tìm kiếm, budget và cơ chế GA đều nằm trong config.
- Outer-test không được dùng trong tối ưu; kiểm thử tự động kiểm tra rò rỉ dữ liệu.
- Checkpoint cho phép tiếp tục khi gián đoạn và tránh đánh giá lại candidate.
- Cache prediction/preprocessing giảm model fit nhưng không thay đổi ngân sách logic.
- `freeze_manifest.json` và `MANIFEST_SHA256.csv` dùng để kiểm tra tính toàn vẹn.
- Nếu không được phép phân phối lại dataset, hãy bỏ `data/processed/` khỏi bản
  công khai và thay bằng hướng dẫn lấy dữ liệu gốc cùng mã tiền xử lý.

