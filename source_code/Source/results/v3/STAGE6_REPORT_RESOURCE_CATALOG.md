# Danh mục tài nguyên viết báo cáo GA-ML

Ngày chốt danh mục: 2026-11-19

## 1. Bộ tài nguyên đã có

### 1.1. Mã nguồn hoàn chỉnh

- `src/ga_ml/`: 42 tệp Python, khoảng 5.054 dòng. Đây là phần mã lõi của dự án.
- `src/run*.py`: 18 chương trình chạy thí nghiệm và phân tích, khoảng 1.679 dòng.
- `configs/`: 30 cấu hình JSON, dùng để tái lập các vòng phát triển và thí nghiệm chính thức.
- `tests/`: 7 tệp kiểm thử, khoảng 654 dòng; kết quả gần nhất là 61/61 kiểm thử đạt.

Các tệp nên trích dẫn hoặc giải thích trực tiếp trong báo cáo:

| Nội dung | Tệp chính | Dùng để trình bày |
|---|---|---|
| Nạp và chia dữ liệu | `src/ga_ml/data/loader.py`, `src/ga_ml/data/split.py` | Quy trình dữ liệu, chống rò rỉ dữ liệu |
| Tiền xử lý | `src/ga_ml/preprocessing/` | Xử lý thiếu, biến đổi đặc trưng, lọc tương quan |
| Mô hình nền | `src/ga_ml/models/logistic.py` | Logistic Regression và baseline |
| Biểu diễn cá thể | `src/ga_ml/optimization/chromosome.py` | Cấu trúc nhiễm sắc thể, miền tham số |
| Hàm thích nghi | `src/ga_ml/optimization/fitness.py` | Công thức mục tiêu và ràng buộc |
| Genetic Algorithm | `src/ga_ml/optimization/genetic_algorithm.py` | Chọn lọc, lai ghép, đột biến, elitism |
| Random Search | `src/ga_ml/optimization/random_search.py` | Đối chứng công bằng theo ngân sách |
| Giao thức đánh giá | `src/ga_ml/v2_engine.py`, `src/ga_ml/v3_protocol.py` | Cross-validation, metric, quy tắc đánh giá |
| Tìm kiếm và lưu trạng thái | `src/ga_ml/v3_search.py`, `src/ga_ml/v3_checkpoint.py`, `src/ga_ml/v3_cache.py` | Tối ưu thời gian, checkpoint, cache |
| Giai đoạn 2–5 | `src/ga_ml/v3_mechanics.py`, `v3_budget_confirmation.py`, `v3_final_confirmation.py`, `v3_stage5_analysis.py` | Tiến trình thực nghiệm và phân tích |

Không nên chép toàn bộ mã vào thân báo cáo. Chỉ đưa pseudocode GA và 2–4 đoạn mã ngắn có giá trị giải thích; mã đầy đủ được nộp kèm repository.

### 1.2. Dữ liệu và dấu vết tái lập

- Dữ liệu đã làm sạch: `data/processed/structurally_clean_data.csv` (khoảng 4,99 MB).
- Cấu hình chính thức: `configs/stage4_final_confirmation_v3.json`.
- Cấu hình phân tích: `configs/stage5_analysis_v3.json`.
- Manifest đóng băng: `results/v3/stage4-final-confirmation-20261119/freeze_manifest.json`.
- Manifest checkpoint: `results/v3/stage4-final-confirmation-20261119/checkpoint_manifest.csv`.
- Manifest phân tích: `results/v3/stage5-analysis-20261119/analysis_manifest.json`.
- Tổng kết kiểm thử: `results/v3/test_summary.txt`.

Khi nộp dữ liệu cần kiểm tra điều khoản phân phối của nguồn gốc bộ dữ liệu. Nếu không được phép đóng gói lại, chỉ nộp hướng dẫn tải, checksum và mã tiền xử lý.

## 2. Hình ảnh và biểu đồ

Toàn bộ hình nằm trong `results/v3/stage5-analysis-20261119/figures/`.

| Hình | Nội dung | Vị trí đề xuất | Mức ưu tiên |
|---|---|---|---|
| `01_budget_performance.png` | Hiệu năng theo ngân sách 20/40/80 | Chương thực nghiệm – chọn ngân sách | Bắt buộc |
| `02_final_metric_comparison.png` | So sánh Baseline, GA, Random Search | Chương kết quả chính | Bắt buộc |
| `03_fold_stability.png` | Độ ổn định theo fold | Phân tích độ tin cậy | Bắt buộc |
| `04_fp_fn_tradeoff.png` | Đánh đổi false positive/false negative | Phân tích nghiệp vụ và threshold | Bắt buộc |
| `05_search_convergence.png` | Quá trình hội tụ của tìm kiếm | Phân tích hành vi GA | Bắt buộc |
| `06_thresholds_features.png` | Ngưỡng và số đặc trưng được chọn | Phân tích nghiệm tối ưu | Nên có |
| `07_error_overlap.png` | Mức chồng lấp lỗi GA và Random Search | Phân tích sâu/ablation | Nên có hoặc phụ lục |
| `08_system_architecture.png` | Kiến trúc và luồng dữ liệu của hệ thống | Chương thiết kế và triển khai | Bắt buộc |
| `09_ga_flowchart.png` | Lưu đồ GA theo protocol cuối | Chương phương pháp | Bắt buộc |
| `10_experimental_protocol.png` | Các giai đoạn phát triển, freeze và final | Chương phương pháp/thực nghiệm | Bắt buộc |

Ba sơ đồ kiến trúc, lưu đồ GA và giao thức đánh giá đã được sinh tự động ở cả PNG và SVG; không cần chạy lại mô hình.

## 3. Các bảng nên đưa vào báo cáo

### 3.1. Bảng bắt buộc trong thân bài

| Bảng cần tạo | Nguồn | Nội dung |
|---|---|---|
| Bộ dữ liệu | dữ liệu + loader | Số mẫu, số đặc trưng, tỷ lệ lớp, dữ liệu thiếu |
| Không gian tìm kiếm | config + `chromosome.py` | Gene, kiểu dữ liệu, min/max hoặc tập giá trị |
| Thiết lập GA | config Stage 2/4 | Population, generation, selection, crossover, mutation, elitism, seed |
| Chọn cơ chế GA | `stage_summary.csv` (21 dòng) | So sánh các biến thể ở Stage 2 |
| Chọn ngân sách | `budget_summary.csv` (6 dòng) | GA và Random Search tại 20/40/80 evaluation |
| Kết quả cuối | `comparison_summary.csv` (3 dòng) | Baseline, GA, Random Search theo F2, PR-AUC, recall, precision, FP, FN |
| Kết quả từng fold | `outer_results.csv` (15 dòng) | Trung bình, độ lệch chuẩn và độ ổn định |
| So sánh ghép cặp | `paired_comparisons.csv` | Chênh lệch GA–Random Search và bất định thống kê |
| Nghiệm được chọn | `selected_chromosomes.csv` (10 dòng) | Bộ gene/siêu tham số cuối theo fold và phương pháp |
| Chi phí tính toán | manifests + progress/decision | Số evaluation, model fit, thời gian, cache/checkpoint |

Các con số trung tâm cần xuất hiện trong bảng kết quả cuối:

| Phương pháp | F2 | PR-AUC | Recall | Precision | FP | FN |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.1975 | 0.1489 | 0.2010 | 0.1904 | 18.2 | 16.6 |
| GA | 0.3205 | 0.1669 | 0.6333 | 0.1120 | 107.6 | 7.6 |
| Random Search | 0.2969 | 0.1641 | 0.5867 | 0.1034 | 108.0 | 8.6 |

Lưu ý diễn giải: GA đạt F2 cao nhất và thắng Random Search ở 3/5 fold, nhưng khoảng tin cậy bootstrap của chênh lệch F2 chứa 0. Vì vậy nên kết luận “GA tốt hơn trong thí nghiệm này” thay vì khẳng định ưu thế thống kê tổng quát.

### 3.2. Bảng chỉ nên để phụ lục hoặc repository

- `stage_results.csv` (63 dòng): kết quả chi tiết biến thể × seed.
- `budget_results.csv` (30 dòng): kết quả ngân sách chi tiết.
- `search_trajectory.csv` (855 dòng): quỹ đạo tìm kiếm.
- `outer_predictions.csv` (4.701 dòng): dự đoán từng mẫu.
- `threshold_curves.csv` (3.240 dòng): toàn bộ đường cong ngưỡng.
- `evaluation_history.csv`: lịch sử từng candidate.

Các bảng này quá dài để in. Trong báo cáo chỉ trình bày bảng tổng hợp và dẫn đường dẫn repository/phụ lục điện tử.

## 4. Báo cáo trung gian dùng làm nguồn viết

| Tài liệu | Nội dung có thể tái sử dụng |
|---|---|
| `results/v3/STAGE1_CLEAN_REPORT.md` | Kiểm tra pipeline sạch, baseline và tính hợp lệ dữ liệu |
| `results/v3/STAGE2_MECHANICS_REPORT.md` | Thí nghiệm chọn cơ chế GA |
| `results/v3/stage3-budget-confirmation-20261118/STAGE3_BUDGET_REPORT.md` | Lý do chọn ngân sách |
| `results/v3/stage4-final-confirmation-20261119/STAGE4_FINAL_REPORT.md` | Kết quả chính thức cuối cùng |
| `results/v3/stage5-analysis-20261119/STAGE5_ANALYSIS_REPORT.md` | Phân tích hậu nghiệm và diễn giải hình |
| `README.md` | Hướng dẫn cài đặt/chạy và cấu trúc dự án |

Các báo cáo này là nguồn ghi chép nội bộ. Khi viết báo cáo học thuật cần chuyển thành lập luận liền mạch, không ghép nguyên văn từng stage.

## 5. Ánh xạ tài nguyên vào các chương

| Chương | Tài nguyên chính |
|---|---|
| 1. Giới thiệu | README, vấn đề mất cân bằng lớp, mục tiêu tối ưu F2 |
| 2. Cơ sở lý thuyết | Tài liệu học thuật về GA, Logistic Regression, Random Search, F2/PR-AUC, cross-validation |
| 3. Phương pháp đề xuất | `chromosome.py`, `fitness.py`, `genetic_algorithm.py`, config, 3 sơ đồ quy trình |
| 4. Thiết kế và cài đặt | Cấu trúc `src/ga_ml`, pipeline, checkpoint/cache, tests |
| 5. Thực nghiệm và kết quả | Báo cáo Stage 2–5, các CSV tổng hợp, 7 biểu đồ |
| 6. Kết luận | `decision.json`, hạn chế thống kê, chi phí tính toán và hướng phát triển |
| Phụ lục | Config, pseudocode, bảng chi tiết, test summary, manifest và hướng dẫn tái lập |

## 6. Tài nguyên bên ngoài còn phải thu thập

Repository đã đủ bằng chứng thực nghiệm nhưng chưa thay thế danh mục tài liệu tham khảo. Cần tìm và quản lý trích dẫn cho các nhóm sau:

1. Genetic Algorithm: nguồn nền tảng và công thức selection/crossover/mutation.
2. Random Search cho tối ưu siêu tham số.
3. Logistic Regression và regularization.
4. F-beta/F2, precision, recall, PR-AUC và bài toán dữ liệu mất cân bằng.
5. Cross-validation/nested evaluation và nguy cơ data leakage.
6. Nguồn gốc, đặc tả và giấy phép của bộ dữ liệu.
7. Các công trình gần đây dùng evolutionary optimization cho machine learning để đối chiếu.

Mỗi công thức hoặc khẳng định lý thuyết chính nên có ít nhất một nguồn học thuật; ưu tiên bài báo gốc, sách chuyên ngành hoặc tài liệu chính thức của bộ dữ liệu.

## 7. Cấu trúc gói nộp đề xuất

```text
GA-ML-submission/
├── report/
│   ├── report.pdf
│   └── figures/                 # 7 hình + 3 sơ đồ
├── source/
│   ├── src/
│   ├── configs/
│   ├── tests/
│   ├── requirements.txt
│   └── README.md
├── results/
│   ├── summary_tables/          # CSV tổng hợp Stage 2–5
│   ├── manifests/               # freeze/checkpoint/analysis
│   └── full_results/            # prediction/curve/history nếu dung lượng cho phép
└── reproducibility/
    ├── commands.md
    ├── environment.txt
    └── data_instructions.md
```

## 8. Checklist trước khi bắt đầu viết

- [ ] Chốt tên đề tài và câu hỏi nghiên cứu.
- [ ] Chốt 6 chương và giới hạn số trang.
- [ ] Xuất bảng mô tả dữ liệu chính xác từ dataset.
- [ ] Xuất bảng không gian gene/min-max từ config chính thức.
- [ ] Vẽ 3 sơ đồ phương pháp/kiến trúc/giao thức.
- [ ] Chuẩn hóa font, màu, độ phân giải và chú thích của 7 biểu đồ.
- [ ] Tạo 8–10 bảng tổng hợp, không đưa CSV dài vào thân bài.
- [ ] Thu thập và quản lý tài liệu tham khảo bên ngoài.
- [ ] Viết hướng dẫn tái lập với đúng lệnh chạy và phiên bản thư viện.
- [ ] Kiểm tra mọi con số trong PDF khớp CSV chính thức.
- [ ] Nêu rõ giới hạn: mẫu nhỏ, 5 outer folds và CI GA–Random Search còn chứa 0.
- [ ] Đóng gói source, config, test, results và checksum dữ liệu.

