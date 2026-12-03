# SECOND GA REPORT — Pipeline V2

## Tóm tắt trạng thái

Pipeline V1 được bảo toàn: 12/12 file kết quả V1 khớp SHA-256 trong `v1_manifest.json`. V2 chạy ở thư mục riêng `results/v2/`; dữ liệu raw, dữ liệu structurally clean và kết quả V1 không bị ghi đè.

27/27 unit/smoke test vượt qua. Smoke 1 seed (inner 2-fold) và development 5 seed (inner 3-fold, population 8, 5 generations) đều chạy thành công. Full official nested CV chưa chạy. Pipeline **chưa đủ điều kiện chạy official** vì ablation A1–A5 chưa hoàn tất và B2 không nhanh hơn B1 trên benchmark nhỏ.

## Kết quả development năm seed

| Phương pháp | F2 mean ± sd | PR-AUC | Recall fail | Precision fail | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.2527 ± 0.0927 | 0.1729 | 0.2952 | 0.1608 | 0.5937 |
| GA V1-compatible | 0.3141 ± 0.0393 | 0.1503 | 0.6667 | 0.1043 | 0.6190 |
| GA V2-A | 0.3258 ± 0.0369 | 0.1557 | 0.6381 | 0.1120 | 0.6330 |
| GA V2-B | **0.3354 ± 0.0321** | **0.1764** | 0.6190 | **0.1259** | **0.6456** |
| Random Search | 0.3255 ± 0.0149 | 0.1677 | **0.7524** | 0.1009 | 0.6315 |

GA V2-A thắng baseline ở 4/5 seed, nhưng chỉ thắng Random Search ở 2/5 seed. GA V2-B thắng Random Search ở 3/5 seed và có F2 trung bình cao hơn 0.0099, nhưng năm split development chưa đủ để tuyên bố ưu thế chắc chắn. V2-B là lựa chọn tốt hơn trong lượt này vì F2, PR-AUC, precision và balanced accuracy đều cao hơn V2-A, đồng thời threshold được chọn hoàn toàn từ inner predictions.

Kết quả V1-compatible (0.3141) rất gần V1 đã báo cáo (0.3139), là kiểm tra hợp lý về khả năng tái lập dù tập seed đã mở từ 3 lên 5.

## Nút thắt và benchmark tốc độ

Development hoàn tất trong 5,499.9 giây wall-clock (91.7 phút) cho năm seed và năm phương pháp. Không so trực tiếp con số này với 48.3 phút của V1 ba seed vì số seed/phương pháp khác nhau.

Profiling cộng dồn cho thấy Logistic Regression fit chiếm 41.38% thời gian stage; thresholding/metric chiếm 5.68%; scaling 1.61%; imputation 0.73%; correlation filter 0.30%. `chromosome_total` bao trùm các stage con nên không cộng độc lập khi diễn giải tỷ lệ.

Benchmark cố định cùng split và cùng bốn candidate:

| Benchmark | Cache | n_jobs | Model fits | Wall time | Kết quả/best tương đương B0 |
|---|---|---:|---:|---:|---|
| B0 | kiểu V1 | 1 | 8 | 9.96s | mốc |
| B1 | đa tầng | 1 | 4 | 3.98s | có/có |
| B2 | đa tầng | 2 | 4 | 4.53s | có/có |

B1 giảm 50% model fits và giảm khoảng 60.0% wall time so với B0. B2 giữ nguyên kết quả nhưng chậm hơn B1 khoảng 13.8% trên benchmark nhỏ do overhead; không có tuyên bố rằng parallel luôn tăng tốc. Peak Python memory tăng từ 19.3 MB (B0) lên 26.3 MB (B1) và 41.9 MB (B2).

## Cache, ngân sách và splits

Model-fit key gồm fold identity, preprocessing, C, class weight và seed; **không chứa decision threshold**. Benchmark xác nhận hai threshold dùng chung prediction, tránh 4/8 fits. Cache preprocessing khóa theo dataset/outer fold/inner fold và hash train/validation indices; transformer chỉ fit inner-training.

Development accounting:

| Method | Requests | Unique chromosomes | Actual model fits | Fitness hits | Preprocess hits | Prediction hits |
|---|---:|---:|---:|---:|---:|---:|
| GA V1-compatible | 200 | 143 | 429 | 57 | 0 | 0 |
| GA V2-A | 200 | 153 | 450 | 47 | 120 | 9 |
| GA V2-B | 200 | 146 | 438 | 54 | 140 | 0 |
| Random Search | 153 | 153 | 459 | 0 | 45 | 0 |

V2-A không giảm tổng fits so với V1-compatible trong search thực tế vì duplicate control tạo nhiều cấu hình model duy nhất hơn; lợi ích threshold cache được chứng minh rõ ở benchmark cố định. Đây là lý do phải báo cả candidate budget lẫn model-fit budget.

GA và Random Search dùng cùng inner split hash ở 5/5 seed. Random Search được cân bằng theo số unique candidate của V2-A trong từng seed. Không có bằng chứng leakage: model input loại `sample_id`, `timestamp`, `label`; outer-test không đi vào evaluator/cache; threshold V2-B chỉ dùng inner out-of-fold predictions.

## Hội tụ, diversity và warnings

GA V2-A có best generation lần lượt 2, 2, 4, 3, 2 và đều chạy hết generation 4; patience=4 chưa kích hoạt early stop. Vì vậy early stopping không tiết kiệm generation trong development này. V2-A/V2-B duy trì unique ratio trung bình 1.00; mean normalized distance lần lượt 0.40/0.36; mutation rate trung bình khoảng 0.17; duplicate count cuối generation bằng 0. Adaptive mutation duy trì diversity nhưng chưa thể gán quan hệ nhân quả nếu chưa có ablation bật/tắt.

Có 10 convergence warnings trong toàn bộ lịch sử: 1 ở V1-compatible, 1 ở V2-A và 8 ở Random Search; không chromosome nào làm dừng thí nghiệm. `convergence_warning_summary.csv` lưu `n_iter`, solver, C, class weight và scaler cho từng fold.

## Gene và ablation

Trong top 10% chromosome, StandardScaler xuất hiện 60/76 (78.9%); missing threshold 0.5 xuất hiện 36/76 (47.4%). Top 20% có indicator True/False gần cân bằng (47.7%/52.3%), cho thấy indicator chưa ổn định. Các best chromosome thay đổi đáng kể giữa seed/fold; bảng correlation chỉ mô tả association, không chứng minh quan hệ nhân quả.

Ablation A0–A5 **chưa chạy đầy đủ**. Lượt smoke có ablation đã bị dừng sau hơn 20 phút vì gộp A1–A5 làm smoke quá nặng; smoke chuẩn sau đó tách ablation và pass. Vì vậy chưa thể kết luận cải thiện chủ yếu đến từ C, class weight, threshold hay preprocessing. `ablation_results.csv` ghi rõ trạng thái chưa chạy thay vì giả lập số.

## Confusion matrix và đánh đổi vận hành

Trung bình mỗi outer test: baseline có 31.6 false positives và 14.8 false negatives; V2-A có 109.0 FP và 7.6 FN; V2-B có 100.8 FP và 7.8 FN; Random Search có 143.4 FP và 5.2 FN. Recall cao hơn giúp giảm bỏ sót fail, nhưng precision thấp làm tăng mạnh sản phẩm pass bị cảnh báo nhầm. V2-B cho cân bằng tốt nhất trong lượt development này, không phải giải pháp precision cao.

## Official experiment và V3

Official 5 outer × 5 seed × population 20 × 15 generations × 3 inner folds có trần khoảng 22,500 inner model fits cho **một** biến thể GA trước cache. Với mean fit development khoảng 3.50 giây, tương đương khoảng 21.9 CPU-giờ/biến thể, chưa tính preprocessing, outer fits và Random Search. Wall time phụ thuộc cache/parallel; nên chạy checkpoint theo seed/fold và cân nhắc protocol trung gian 3×3 với 5 seed trước.

Trước official cần: (1) hoàn tất ablation A1–A5 có checkpoint, ít nhất năm seed cho cấu hình đã xác nhận; (2) benchmark parallel lớn hơn để amortize overhead; (3) thêm checkpoint/resume và cache chia sẻ an toàn giữa ablation; (4) quyết định V2-B hay fixed model-fit budget làm protocol chính. V3 chỉ nên cân nhắc feature selection/PCA/sampling/outlier/model mới sau khi các mục này hoàn tất.

