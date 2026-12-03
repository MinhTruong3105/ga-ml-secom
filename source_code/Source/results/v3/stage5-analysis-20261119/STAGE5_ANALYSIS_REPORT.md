# Giai đoạn 5 — Phân tích kết quả và trực quan hóa

## Kết luận điều hành

GA V3 là phương pháp đứng đầu theo luật đã đóng băng: F2=0.3205, so với Random Search=0.2969 và baseline=0.1975.
GA thắng 3/5 outer fold; chênh lệch F2 trung bình +0.0235, bootstrap CI [-0.0085, +0.0556] vẫn chứa 0.

## Hiệu quả ngân sách

Budget 40 được giữ cho phát triển vì đạt 96,4% F2 của budget 80 với một nửa logical fits. Budget 80 chỉ dùng cho xác nhận cuối; không có cơ sở để tiếp tục tăng ngân sách trên cùng dữ liệu.

## Trade-off vận hành

So với Random Search, GA tăng recall từ 0.5867 lên 0.6333, giảm FN từ 8.6 xuống 7.6, trong khi FP gần tương đương (107.6 so với 108.0).
So với baseline, GA giảm FN từ 16.6 xuống 7.6 nhưng tăng FP từ 18.2 lên 107.6; đây là đánh đổi chính cần trình bày trong bảo vệ.

## Chồng lấp lỗi GA–Random Search

Cả hai đúng: 874 mẫu; chỉ GA đúng: 117; chỉ Random Search đúng: 110; cả hai sai: 466.

## Độ ổn định và giới hạn

Độ lệch chuẩn F2 của GA là 0.0429, Random Search là 0.0288. Chỉ có 5 outer fold và CI chênh lệch chứa 0, vì vậy kết quả là bằng chứng cấp đồ án chứ không phải khẳng định ưu thế phổ quát.
Outer predictions đã được dùng chỉ để phân tích sau khi protocol đóng băng; Giai đoạn 5 không fit hoặc điều chỉnh bất kỳ mô hình nào.

## Hình sử dụng trong báo cáo

1. `figures/01_budget_performance.png` — chọn ngân sách.
2. `figures/02_final_metric_comparison.png` — so sánh metric cuối.
3. `figures/03_fold_stability.png` — độ ổn định theo fold.
4. `figures/04_fp_fn_tradeoff.png` — trade-off FP/FN.
5. `figures/05_search_convergence.png` — hội tụ GA/Random Search.
6. `figures/06_thresholds_features.png` — threshold và feature.
7. `figures/07_error_overlap.png` — lỗi chồng lấp.
8. `figures/08_system_architecture.png` — kiến trúc hệ thống.
9. `figures/09_ga_flowchart.png` — lưu đồ GA.
10. `figures/10_experimental_protocol.png` — giao thức thực nghiệm.
