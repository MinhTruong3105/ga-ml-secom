# Báo cáo phiên bản GA đầu tiên — development mode

## Tóm tắt

Thí nghiệm dùng 1567 mẫu, 474 feature và 3 seed: [42, 43, 44]. Đây là development mode (mỗi seed dùng một stratified train/test split; fitness dùng inner Stratified 3-fold). Kết quả chỉ dùng xác nhận pipeline và hành vi GA, chưa phải kết luận chính thức từ nested 5-fold.

| Phương pháp | F2 outer mean | PR-AUC mean | Recall mean | Precision mean | Balanced accuracy mean | Feature tới model mean |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.2457 | 0.1695 | 0.2857 | 0.1579 | 0.5900 | 808.0 |
| GA | 0.3139 | 0.1556 | 0.6825 | 0.1012 | 0.6234 | 487.3 |
| Random Search | 0.3257 | 0.1553 | 0.6825 | 0.1059 | 0.6325 | 720.3 |

## Trả lời các câu hỏi nghiên cứu

1. **GA tối ưu gì?** Ngưỡng missing, missing indicator, scaler, ngưỡng correlation, `C`, trọng số lớp fail và decision threshold.
2. **Vì sao Logistic Regression?** Huấn luyện nhanh, xác suất đầu ra rõ ràng và giúp tách hành vi GA khỏi độ phức tạp mô hình.
3. **Mã hóa chromosome:** bốn gene rời rạc và ba gene liên tục; `C = 10^log10_C`.
4. **Fitness:** mean inner F2 trừ `lambda_feature × selected_feature_ratio`; lambda hiện là 0.0. F2 chưa phạt và penalty được lưu riêng.
5. **Chống leakage:** optimizer chỉ nhận outer-training; mọi missing filter, median imputer, missing indicator, correlation filter và scaler được fit lại trong từng inner-training fold. Indicator được ghép lại sau correlation filter nên không bị loại nhầm. Outer-test chỉ được dự đoán một lần sau lựa chọn.
6. **GA so với baseline:** chênh lệch F2 outer trung bình là +0.0682; GA thắng baseline ở 2/3 seed. GA tăng recall nhưng PR-AUC trung bình thấp hơn baseline -0.0139, phù hợp với việc fitness tối ưu F2 chứ không tối ưu chất lượng xếp hạng xác suất.
7. **GA so với Random Search:** chênh lệch F2 outer trung bình là -0.0118; GA thắng ở 1/3 seed. Phương pháp thắng theo seed là {42: 'random_search', 43: 'ga', 44: 'baseline'}. Hai phương pháp dùng cùng số pipeline thực sự được huấn luyện trong từng run.
8. **Hội tụ:** nghiệm tốt nhất xuất hiện ở các thế hệ [3, 2, 2].
9. **Ổn định qua seed:** F2 outer của GA có mean 0.3139 và std 0.0435.
10. **Gene thường gặp trong nghiệm GA:** missing threshold=0.7, indicator=False, scaler=standard, correlation threshold=0.99. Median của ba nghiệm tốt là C=0.00171796, fail weight=11.378, decision threshold=0.438.
11. **Số feature/thời gian:** GA đưa trung bình 487.3 feature vào model, ít hơn baseline 320.7 feature. Thời gian trung bình mỗi run GA là 250.33s, baseline 6.89s. Tổng thời gian tuần tự của development run khoảng 48.3 phút.
12. **Hội tụ sớm:** diversity duy nhất ở thế hệ cuối trung bình 0.792; các seed kết thúc với 5–8 chromosome duy nhất trên quần thể 8. Best xuất hiện ở thế hệ 2–3 và không cải thiện ở 1–2 thế hệ cuối, nhưng diversity chưa sụp đổ hoàn toàn; đây là plateau ngắn, chưa đủ chứng minh hội tụ sớm nghiêm trọng.
13. **Nguồn vấn đề:** dữ liệu gây nhiễu fitness vì chỉ có ít fail; mô hình tuyến tính có thể underfit; GA có thể mất diversity hoặc overfit inner folds.
14. **Phiên bản tiếp theo:** trước hết chạy nested 5-fold với 5–10 seed; sau đó mới cân nhắc feature selection, PCA, sampling, outlier strategy và mô hình khác.

## Cache và ngân sách

GA có tổng 83 pipeline thực sự được đánh giá và 37 cache hit. Random Search có 83 pipeline thực sự được đánh giá. Ngân sách được cân bằng theo từng seed/outer fold.

Tương ứng, GA thực hiện 249 lần fit inner-fold và Random Search thực hiện 249 lần. Có 0 evaluation lỗi và 9 cảnh báo hội tụ trong toàn bộ lịch sử; các nghiệm GA được chọn cuối cùng có 0 cảnh báo.

## Hạn chế

- Development mode không thay thế nested 5-fold chính thức.
- Decision threshold được tối ưu trên inner folds nên có thể dao động khi chỉ có ít mẫu fail.
- Không được diễn giải chênh lệch nhỏ giữa ba phương pháp là kết luận chắc chắn nếu chưa chạy thêm seed và outer folds.
- Correlation pruning là gene tốn thời gian nhất trong v1; full nested 5-fold nên có checkpoint và cache preprocessing trước khi chạy dài.
