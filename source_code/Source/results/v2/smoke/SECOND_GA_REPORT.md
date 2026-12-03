# SECOND GA REPORT — Pipeline V2

## Trạng thái

- Pipeline V1 được bảo toàn bằng manifest/hash; output V2 ở thư mục riêng.
- Chế độ đã chạy: `smoke`; seed: [42].
- Đủ điều kiện chạy official: **chưa**.

## Kết quả outer thực tế

| Method | F2 mean | PR-AUC | Recall | Precision | Balanced accuracy |
|---|---:|---:|---:|---:|---:|
| baseline | 0.1282 | 0.1186 | 0.1429 | 0.0909 | 0.5202 |
| ga_v1_compatible | 0.2155 | 0.1315 | 0.2381 | 0.1562 | 0.5730 |
| ga_v2a | 0.1938 | 0.1252 | 0.2381 | 0.1111 | 0.5508 |
| ga_v2b | 0.3006 | 0.1446 | 0.9048 | 0.0819 | 0.5889 |
| random_search | 0.2033 | 0.1859 | 0.2381 | 0.1282 | 0.5610 |

## Hiệu năng và cache

Cache nhiều tầng khóa theo dataset/outer fold/inner fold. Transformer chỉ fit trên inner-training; threshold không thuộc model-fit key, vì vậy thay threshold chỉ tính lại metric.
Tổng model fit thực tế: 50; prediction cache hit: 0; fitness cache hit: 5.

Benchmark chỉ được kết luận từ các hàng có `status=completed`; cấu hình chưa chạy được ghi rõ, không nội suy.

## Ablation và gene

Ablation A0–A5 được lưu trong `ablation_results.csv`. Các bảng top gene chỉ mô tả liên hệ, không chứng minh quan hệ nhân quả.

## Diễn giải lỗi phân loại

Recall fail cao hơn làm giảm false negative (bỏ sót sản phẩm lỗi), nhưng precision thấp làm tăng false positive (sản phẩm pass bị cảnh báo nhầm).

## Hội tụ, cảnh báo và giới hạn

Early stopping, mutation rate, diversity và duplicate count nằm trong `generation_history.csv`; số vòng lặp/cảnh báo Logistic Regression nằm trong `convergence_warning_summary.csv`.

Song song hóa được cấu hình ở cấp chromosome nhưng bản triển khai hiện dùng main-process cache owner để bảo toàn determinism và tránh ghi CSV đồng thời; benchmark không được gắn nhãn tăng tốc song song nếu chưa đo.

## Official experiment

Ước tính: khoảng 4500 inner-fold fit trước cache; 2.6 giờ CPU theo mean fit development. Full official chưa được tự động chạy.
